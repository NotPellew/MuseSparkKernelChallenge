#!/usr/bin/env python3
"""M0e box measurement (PREREG_m0e.md), inside the judge image; one stage per process (run_m0e.sh):

  warm    build the SC6 (main, small) libraries, then a throwaway preparation on a synthetic layer (RUN_TEMPLATE 4)
  part_a  derivation items: the small build's clean iso1024 block statistics and its planted defects (no admission)
  part_b  held-out items: production admission (admission.prepare_layer) with the frozen Part A bounds, then planted
          defects through both builds, the mixed-route mutants, and once the real quantization hook and forward

Every item writes one JSON at once (positions and statistics only: no weight or scale value). Reuses by pinned md5:
serving/m0_20261104_realprobe/box/realprobe.py (real layer and norm construction, server publish, configs) and
serving/m0_20261104_gate/box/gate_lib.py (the defect planters and dose). The M0e package comes from the tree.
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
EXPERT_P, ROW_P, JSTAR_ALIGN = 5, 7, 16  # planted expert block, its planted row, O-group width
Q_EXPERT_SHARE, K_EPS = 0.465, 3.8e-3
REQUIRED = {"Q-expert": "bias", "K-expert": "bias", "K-expert-neg": "bias", "K-scale16": "excess", "O-group16": "excess"}
MIXED_MUTANTS = ("drop_second_route", "weight_pairing", "expert_swap")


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
            return json.loads((self.fetch / "fetch_state.json").read_text()).get("status") in ("complete", "stopped", "aborted")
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


def modules():
    rp = load_pinned("realprobe", next(p for p in PINS if p.name == "realprobe.py"))
    gl = load_pinned("gate_lib", next(p for p in PINS if p.name == "gate_lib.py"))
    import sglang.srt.layers.moe.muse_spark_wgs.admission as adm

    cap = []

    class Cap(logging.Handler):
        def emit(self, record):
            cap.append(record.getMessage())

    adm.logger.addHandler(Cap())
    adm.logger.setLevel(logging.INFO)
    return rp, gl, adm, cap


@contextlib.contextmanager
def ep_rank(rank: int, size: int = 8):
    """One GPU stands for one EP8 rank: get_parallel() reports EP `size`, rank `rank` (all else unchanged)."""
    import sglang.srt.runtime_context as rc

    orig = rc.get_parallel
    real = orig()
    rc.get_parallel = lambda: types.SimpleNamespace(moe_ep_size=size, moe_ep_rank=rank, real=real)
    try:
        yield
    finally:
        rc.get_parallel = orig


class CountingExt:
    """Records the token count of every launch, for the hard path check."""

    def __init__(self, ext):
        self.ext, self.calls, self.__name__ = ext, [], ext.__name__

    def okc_run(self, *args):
        self.calls.append(int(args[2].shape[0]))
        return self.ext.okc_run(*args)


# --------------------------------------------------------------------------------------------- pieces
def build_fast(adm, layer):
    """The FastMoe admission builds, without its checks (Part A, defects): same defines, banks and slots."""
    s13, s2 = layer.gate_up_proj_weight_scale, layer.down_proj_weight_scale
    prmt = adm.packing.scales_prmt_exact(s13, s2)
    sc6 = prmt and adm.packing.scales_sc6_exact(s13, s2)
    defines = adm.build.kernel_defines(prmt=prmt, sc6=sc6)
    exts = tuple(adm.build.load_kernel(d, deadline=time.monotonic() + adm.build.BUILD_TIMEOUT_S) for d in defines)
    banks = adm.packing.build_banks(layer, sc6=sc6)
    norm = layer._modules["post_expert_norm"]
    fast = adm.runner.FastMoe(weights=adm._weight_slots(layer, banks=banks, norm_w=adm._kernel_norm_weight(norm)),
                              local_start=int(layer.local_expert_offset), defines=defines, exts=exts, post_expert_norm=norm,
                              device=layer.gate_up_proj.device)
    return fast, sc6


def run_build(adm, fast, build, x, ids, tw):
    """iso1024 through one build: main = one launch (chunks 384/384/256), small = 32 launches of one block."""
    import torch

    if build == "main":
        return adm.runner.run(fast, x=x, ids=ids, tw=tw)
    rows = x.shape[0] // 32
    return torch.cat([adm.runner.run(fast, x=x[i:i + rows], ids=ids[i:i + rows], tw=tw[i:i + rows]) for i in range(0, x.shape[0], rows)])


def path_check(adm, fast, x, ids, tw) -> tuple:
    """Hard check: both libraries are the expected builds, and each iso1024 run used only its own build."""
    cuda = adm.build.cuda_source()
    main, small = (CountingExt(e) for e in fast.exts)
    fast.exts = (main, small)
    outs = {b: run_build(adm, fast, b, x, ids, tw) for b in ("main", "small")}
    fast.exts = (main.ext, small.ext)
    want = [adm.build.extension_name(adm.build._with_dq7(d), cuda, "90a") for d in fast.defines]
    rec = {"defines": [list(d) for d in fast.defines], "names": [main.__name__, small.__name__], "want_names": want,
           "main_calls": main.calls, "small_calls": small.calls}
    rec["ok"] = (rec["names"] == want and "-DOKC_WGSDAI=0" in fast.defines[1] and "-DOKC_WGSDAI=0" not in fast.defines[0]
                 and main.calls == [384, 384, 256] + [] and small.calls == [32] * 32)
    return rec, outs


def block_rec(adm, out, ref) -> dict:
    bias, excess = adm.selftest.block_stats(out, ref, blocks=32)
    return {"bias": [float(v) for v in bias], "excess": [float(v) for v in excess]}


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
    j0 = JSTAR_ALIGN * (jstar // JSTAR_ALIGN)
    r = 32 * EXPERT_P + ROW_P
    o[r, j0:j0 + 16] = (o[r, j0:j0 + 16].double() * 2).float().to(torch.bfloat16)
    out.append(rec("O-group16", o, group_start=j0, row=r))
    return out


def mixed_rec(adm, fast, layer, lo, n_glob) -> dict:
    """The loose mixed-route statistic on the clean batch and on the three kernel-input mutants (both builds, T784)."""
    import torch

    st = adm.selftest
    x, ids, tw, n_local = st.mixed_batch(st._MIXED_TOKENS, n_glob, lo, st._MIXED_SEED, x_dev(fast))
    args = {"layer": layer, "gs13": fast.weights[2], "gs2": fast.weights[5], "eff": 1.0 + fast.weights[7].double(), "lo": lo,
            "check_time": lambda s: None}
    ref = st._reference(x=x, ids=ids, tw=tw, **args)
    stat = lambda o: st.mixed_statistic(out=o, ref=ref, ids=ids, tw=tw, lo=lo, n_local=n_local)  # noqa: E731
    local = (ids >= lo) & (ids < lo + 32)
    tok, slot = torch.arange(ids.shape[0], device=ids.device)[:, None], torch.arange(8, device=ids.device)[None, :]
    outside = (lo + 32 + (tok + 37 * slot) % (n_glob - 32)) % n_glob  # the id mixed_batch gives a non-local slot
    order = torch.where(local, tw, torch.full_like(tw, -1.0)).argsort(dim=1, descending=True)
    second = order[:, 1]
    drop = ids.clone()
    rows = torch.nonzero(n_local >= 2).flatten()
    drop[rows, second[rows]] = outside[rows, second[rows]].to(drop.dtype)
    pair = tw.clone()
    for i in rows.tolist():
        s = [int(v) for v in torch.nonzero(local[i]).flatten()]
        vals = [float(tw[i, k]) for k in s]
        for k, v in zip(s, vals[1:] + vals[:1]):
            pair[i, k] = v
    swap = ids.clone()
    first = order[:, 0]
    rows1 = torch.nonzero(n_local >= 1).flatten()
    swap[rows1, first[rows1]] = (lo + (ids[rows1, first[rows1]] - lo + 16) % 32).to(swap.dtype)
    rec = {"clean": stat(adm.runner.run(fast, x=x, ids=ids, tw=tw)), "bound": st.MIXED_BOUND}
    for name, (i2, t2) in {"drop_second_route": (drop, tw), "weight_pairing": (ids, pair), "expert_swap": (swap, tw)}.items():
        try:
            rec[name] = stat(adm.runner.run(fast, x=x, ids=i2, tw=t2))
        except st.AdmissionRejected as exc:  # a nonzero empty row or nonfinite output counts as detected
            rec[name] = float("inf")
            rec[name + "_reason"] = str(exc)
    return rec


def x_dev(fast):
    return fast.device


def item_tensors(rp, S, L, r, tc):
    small = {s: S.load(f"L{L}.{s}") for s in rp.SMALL}
    t = rp.rank_tensors(S, L, r, small)
    norm = rp.real_post_norm(small["post_expert_norm.weight"], float(tc["post_norm_eps"]), L)
    return t, norm


def iso_inputs(adm, lo, dev):
    st = adm.selftest
    return st._isolation(st._ISO_TOKENS, 256, lo, st._ISO_SEED, dev)


# --------------------------------------------------------------------------------------------- stages
def stage_warm(a, out: Path, res: dict) -> dict:
    import torch

    rp, gl, adm, cap = modules()
    res["server"] = rp.publish_judge()
    t0 = time.time()
    defines = adm.build.kernel_defines(prmt=True, sc6=True)
    res["defines"] = [list(d) for d in defines]
    for d in defines:
        progress(out, f"cpu:warm:build:{len(res.setdefault('built', []))}")
        adm.build.load_kernel(d, deadline=time.monotonic() + adm.build.BUILD_TIMEOUT_S)
        res["built"].append(round(time.time() - t0, 1))
    gen = torch.Generator(device="cpu").manual_seed(1)
    syn = types.SimpleNamespace(
        gate_up_proj=torch.randint(0, 256, (32, 8192, 2048), generator=gen, dtype=torch.uint8).to(DEV),
        gate_up_proj_weight_scale=torch.randint(0x40, 0x48, (32, 8192, 256), generator=gen, dtype=torch.uint8).view(torch.float8_e4m3fn).to(DEV),
        down_proj=torch.randint(0, 256, (32, 4096, 2048), generator=gen, dtype=torch.uint8).to(DEV),
        down_proj_weight_scale=torch.randint(0x40, 0x48, (32, 4096, 256), generator=gen, dtype=torch.uint8).view(torch.float8_e4m3fn).to(DEV),
        gate_up_proj_weight_scale_2=torch.full((32, 2), 2.0**-9, device=DEV), down_proj_weight_scale_2=torch.full((32,), 2.0**-9, device=DEV),
        local_expert_offset=64, _modules={"post_expert_norm": rp.real_post_norm(torch.zeros(4096, dtype=torch.bfloat16), 1e-8, 1)})
    progress(out, "gpu:warm:throwaway")
    fast, sc6 = build_fast(adm, syn)
    x, ids, tw = iso_inputs(adm, 64, fast.device)
    rec, outs = path_check(adm, fast, x, ids, tw)
    ref = adm.selftest._reference(layer=syn, x=x, ids=ids, tw=tw, gs13=fast.weights[2], gs2=fast.weights[5],
                                  eff=1.0 + fast.weights[7].double(), lo=64, check_time=lambda s: None)
    res["throwaway"] = {"path_ok": rec["ok"], "sc6": sc6, "finite": bool(torch.isfinite(outs["main"].float()).all()),
                        "ref_finite": bool(torch.isfinite(ref.float()).all())}
    torch.cuda.synchronize()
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
        try:
            rec = per_item(rp, gl, adm, cap, S, tc, qc, it)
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


def part_a_item(rp, gl, adm, cap, S, tc, qc, it) -> dict:
    t, norm = item_tensors(rp, S, it["layer"], it["rank"], tc)
    lo = 32 * it["rank"]
    layer = rp.real_layer(qc, lo, t, norm)
    fast, sc6 = build_fast(adm, layer)
    x, ids, tw = iso_inputs(adm, lo, fast.device)
    ref = adm.selftest._reference(layer=layer, x=x, ids=ids, tw=tw, gs13=fast.weights[2], gs2=fast.weights[5],
                                  eff=1.0 + fast.weights[7].double(), lo=lo, check_time=lambda s: None)
    path, outs = path_check(adm, fast, x, ids, tw)
    rec = {"build": rp.build_of(fast.defines[0]), "path": path, "clean": {b: block_rec(adm, o, ref) for b, o in outs.items()}}
    rec["defects"] = plant(adm, gl, layer, fast, "small", x, ids, tw, ref, outs["small"])
    return rec


def part_b_item(rp, gl, adm, cap, S, tc, qc, it) -> dict:
    import torch

    t, norm = item_tensors(rp, S, it["layer"], it["rank"], tc)
    lo = 32 * it["rank"]
    layer = rp.real_layer(qc, lo, t, norm)
    n0 = len(cap)
    t0 = time.time()
    try:
        with ep_rank(it["rank"]):
            fast = adm.prepare_layer(layer, group_size=16)
        outcome = "fast" if fast is not None else "stock"
    except adm.FastMoeIntegrityError as exc:
        fast, outcome = None, f"integrity: {exc}"
    rec = {"admission": {"outcome": outcome, "seconds": round(time.time() - t0, 2), "log": cap[n0:][-4:]}}
    if fast is None:
        return rec
    rec["build"] = rp.build_of(fast.defines[0])
    x, ids, tw = iso_inputs(adm, lo, fast.device)
    ref = adm.selftest._reference(layer=layer, x=x, ids=ids, tw=tw, gs13=fast.weights[2], gs2=fast.weights[5],
                                  eff=1.0 + fast.weights[7].double(), lo=lo, check_time=lambda s: None)
    rec["path"], outs = path_check(adm, fast, x, ids, tw)
    rec["clean"] = {b: block_rec(adm, o, ref) for b, o in outs.items()}
    rec["defects"] = [d for b in ("main", "small") for d in plant(adm, gl, layer, fast, b, x, ids, tw, ref, outs[b])]
    rec["mixed"] = mixed_rec(adm, fast, layer, lo, 256)
    if not HOOK_DONE:
        rec["hook"] = hook_rec(rp, adm, qc, t, norm, lo, it["rank"])
        HOOK_DONE.append(it["tag"])
    del fast, layer
    torch.cuda.synchronize()
    return rec


HOOK_DONE: list = []


def hook_rec(rp, adm, qc, t, norm, lo, rank) -> dict:
    """The real quantization hook on a fresh layer (fast path expected), then the experts forward against runner.run."""
    import torch

    layer = rp.real_layer(qc, lo, t, norm)
    natives = ("gate_up_proj", "gate_up_proj_weight_scale", "down_proj", "down_proj_weight_scale")
    with ep_rank(rank):
        layer.quant_method.process_weights_after_loading(layer)
    fast = layer.fast_moe
    rec = {"fast": fast is not None, "natives_freed": [n for n in natives if n not in layer._parameters],
           "buffers": sorted(k for k, _ in layer.named_buffers() if k.startswith("_fast_moe")),
           "derived_weight_cache_error": bool(getattr(layer, "_derived_weight_cache_error", None)), "forwards": []}
    if fast is None:
        return rec
    st = adm.selftest
    for T in (1, 8, 33, 400):
        x, ids, tw = st._synthetic(T, 256, lo, 500 + T, fast.device)
        y = layer._forward_marlin(x, tw, ids, layer.post_expert_norm)
        z = adm.runner.run(fast, x=x, ids=ids, tw=tw)
        rec["forwards"].append({"T": T, "finite": bool(torch.isfinite(y.float()).all()),
                                "equal_to_runner": bool(torch.equal(y.view(torch.int16), z.view(torch.int16)))})
    return rec


def stage_part_a(a, out, res):
    return run_items(a, out, res, "A", part_a_item)


def stage_part_b(a, out, res):
    bounds = Path(a.bounds)
    got = hashlib.sha256(bounds.read_bytes()).hexdigest()
    if got != a.bounds_sha256:
        raise SystemExit(f"Part A artifact hash {got} != sealed {a.bounds_sha256}: Part B refuses to run")
    art = json.loads(bounds.read_text())
    if not art.get("separable"):
        raise SystemExit("Part A artifact says the small build is not separable: Part B refuses to run")
    import sglang.srt.layers.moe.muse_spark_wgs.selftest as st

    st.SMALL_BLOCK_BOUNDS = (art["bias"]["bound"], art["excess"]["bound"])
    res["small_bounds"] = list(st.SMALL_BLOCK_BOUNDS)
    res["bounds_sha256"] = got
    return run_items(a, out, res, "B", part_b_item)


STAGES = {"warm": stage_warm, "part_a": stage_part_a, "part_b": stage_part_b}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=sorted(STAGES))
    ap.add_argument("--out", required=True)
    ap.add_argument("--budget-s", type=float, default=300.0)
    ap.add_argument("--bounds")
    ap.add_argument("--bounds-sha256")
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
