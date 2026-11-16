#!/usr/bin/env python3
"""M0d real-weight probe: GPU stages (run inside the judge image by run_realprobe.sh; one stage per process).

M0E V17 COPY for SGLang 297e54fd (serving/m0e_20261110_v17/box/m0e_probe.py loads it by pinned md5): the bytes of
serving/m0_20261104_realprobe/box/realprobe.py (md5 29f0846e) with exactly three lines changed, each marked V17-297:
ROOT names that directory explicitly (this copy lives elsewhere; MAN, the official configs and the tensor map stay
that packet's, Sol's later-job note), and the two imports m0e_probe's calls reach (real_post_norm, real_layer) name
the modules 297e54fd moved into srt/layers/muse_spark/ (muse_spark_layers.py byte-identical, only moved;
MuseSpark1xFp4Experts keeps its keyword constructor). Functions m0e_probe does not call are unchanged and not used.

Frozen M0d = serving/release_m0d_20261104/patch.diff (d3dc7926), module 36e9d2b9, SGLang a55ab7d5. NOTHING here changes
the patch or the module: the module is imported from the launcher's tree (base + the 4 overlay files, md5-checked) and
driven through its own load-time path. The qualification driver serving/m0_20261103/box/m0_box.py (md5 65a867d7) is
imported by path for its pinned checks, synthetic weights, stock Marlin comparator, metrics, numerics rules and soak.

Stages (README.md, PREREG.md):
  q5build    Q5: 8 rank processes start together in the judge-default container (root, no TORCH_EXTENSIONS_DIR / HOME /
             TRITON_CACHE_DIR / MAX_JOBS override); each builds the real MuseSpark1xFp4Experts at its EP offset with the
             qualification's synthetic (SC6-eligible) weights and runs the REAL quant hook (prepare_layer: build, repack,
             self-test); then where the build wrote, how long it took, how the ranks behaved
  q5rank     one such rank (internal)
  stockwarm  stock Marlin's first calls (JIT) in the same default environment; report only; runs beside q1
  q1         Q1: real expert tensors of layers 59, 2, 31 at all 8 EP offsets through the REAL hook (prepare_layer with the
             full first-layer sweep forced), fast / fallback + reason, the build selected (SC6 / PRMT / LUT), and every
             self-test gate's observed value vs its bound, re-derived in full precision
  q3         Q3: M0d vs stock Marlin vs stock A/A on the Q1 layers at T1, T4 and the 20 judge widths, real-structure inputs
  q2         Q2: every NVFP4 layer 1-60: the guards that need no expert bytes, plus the sampled scale bytes
  q4         Q4: synthetic weights at the 14 widths without a numeric case: the qualification's numerics rules (its own
             numerics_verdict) and a bit-exact queued-vs-synced soak (its own soak_one)
Exit: 0 when the stage wrote its JSON (whatever the verdict; the summary judges); 4 crash. Every stage saves its JSON after
every item, writes progress.txt ("wait:..." while waiting for data, "gpu:..." / "cpu:..." while working) so the
summary can tell a data wait from a hang when the launcher's cap kills a stage.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import logging
import math
import os
import pwd
import re
import shutil
import subprocess
import sys
import time
import traceback
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1] / "m0_20261104_realprobe"   # V17-297: this copy lives in serving/m0e_20261110_v17/box/
REPO = HERE.parents[2]
MAN = ROOT / "manifest"
M0BOX = REPO / "serving/m0_20261103/box/m0_box.py"
M0BOX_MD5 = "65a867d716b99ea4140c6e798d6fd2ca"
MODULE_MD5 = "36e9d2b9711455b78be3d1de0f9525e4"
PATCH = REPO / "serving/release_m0d_20261104/patch.diff"
PATCH_MD5 = "d3dc7926f67935872d8a0234ffd25c6b"
JUDGE_WIDTHS = (8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160, 176, 192, 208, 224, 240, 256)
Q3_T = (1, 4) + JUDGE_WIDTHS
Q3_ORACLE_T = (1, 8, 32, 128, 256)
Q3_FAMILIES = ("R", "E")
Q4_T = (24, 40, 48, 56, 80, 96, 112, 144, 160, 176, 192, 208, 224, 240)
Q4_SOAK = {"replays": 300, "inputs": 8, "synced": 3, "ring": 50, "flush_mb": 512}
Q1_LAYERS = (1, 2, 31, 59)   # round 3 (T3 decision 4): serving's increasing layer order; layer 1 first
Q1_FIRST = 1
SHORT_LABELS = ("T16", "T128", "iso32", "iso128", "empty")   # the module's later-layer sweep (_LAYER_SIZES + isolation + empty)
RANKS = tuple(range(8))
NVFP4_LAYERS = tuple(range(1, 61))
BIG = ("gate_up_proj", "gate_up_proj_weight_scale", "down_proj", "down_proj_weight_scale")
SMALL = ("post_expert_norm.weight", "gate_up_proj_weight_scale_2", "down_proj_weight_scale_2", "gate_up_proj_input_scale",
         "down_proj_input_scale")
FRONT = ("pre_feedforward_layernorm.weight", "gate.weight", "gate.e_score_correction_bias", "pre_expert_proj.weight",
         "pre_expert_norm.weight")
DT = {"U8": "uint8", "F8_E4M3": "float8_e4m3fn", "F32": "float32", "BF16": "bfloat16"}
SC6_LO, PRMT_LO, PRMT_HI = 0x40, 0x08, 0x7E
DEV = os.environ.get("RP_DEVICE", "cuda")   # "cpu" only in the CPU integration fixture
log = logging.getLogger("realprobe")


# ---------------------------------------------------------------------------------------------- plumbing
def now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def md5(p) -> str:
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def write_json(path: Path, value) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=1, default=str))
    tmp.replace(path)


def progress(out: Path, step: str) -> None:
    tmp = out / "progress.tmp"
    tmp.write_text(f"{step}\n{now()}\n")
    tmp.replace(out / "progress.txt")


def finite(x) -> bool:
    return isinstance(x, (int, float)) and math.isfinite(x)


def m0box():
    if md5(M0BOX) != M0BOX_MD5:
        raise SystemExit(f"PIN MISMATCH {M0BOX}")
    spec = importlib.util.spec_from_file_location("m0_box", M0BOX)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["m0_box"] = mod
    spec.loader.exec_module(mod)
    if mod.LOCAL or mod.FORCE_SET:
        raise SystemExit("M0_BOX_LOCAL / M0_BOX_FORCE_FAIL must be unset on the box")
    return mod


def pins_check(B) -> dict:
    """The qualification's own env_check (H200 sm_90, every module pinned, the tree's module is M0d, nothing imported yet),
    plus the frozen patch."""
    info = B.env_check()
    if md5(PATCH) != PATCH_MD5:
        raise SystemExit(f"PIN MISMATCH {PATCH}")
    info["patch_md5"] = PATCH_MD5
    return info


def fast_module(B):
    """The module exactly as the SGLang hook imports it (the tree's M0d file), with its log captured."""
    import sglang.srt.layers.moe.muse_spark_fast_moe as M

    if md5(M.__file__) != MODULE_MD5:
        raise SystemExit(f"PIN MISMATCH {M.__file__}")
    cap = B.LogCapture()
    M.logger.addHandler(cap)
    M.logger.setLevel(logging.INFO)
    M._rp_log = cap
    return M


def publish_judge() -> dict:
    """The judge's MoE flags as a published server config (--quantization modelopt_fp4 --moe-runner-backend marlin; the
    overlap modes the module refuses are off, as in the judge's flags). TP/EP live in the layer's own constructor arguments
    (32 local experts at offset 32 x rank), exactly what EP8 hands MuseSpark1xFp4Experts."""
    from sglang.srt.layers.moe.utils import initialize_moe_config
    from sglang.srt.runtime_context import SpawnRanks, get_disagg, get_exec, publish, reset_context
    from sglang.srt.server_args import ServerArgs

    how = "explicit --quantization modelopt_fp4 --moe-runner-backend marlin"
    reset_context()
    try:
        publish(ServerArgs(model_path="dummy", quantization="modelopt_fp4", moe_runner_backend="marlin"), role="test",
                ranks=SpawnRanks(world_rank=0, dp_rank=None))
    except Exception as exc:  # noqa: BLE001  (the qualification's proven default publish; 'auto' resolves to Marlin on SM90)
        how = f"default ServerArgs (explicit flags refused: {type(exc).__name__}: {str(exc)[:160]})"
        reset_context()
        publish(ServerArgs(model_path="dummy"), role="test", ranks=SpawnRanks(world_rank=0, dp_rank=None))
    initialize_moe_config()
    from sglang.srt.layers.moe.utils import get_moe_runner_backend

    ov = get_exec().overlap
    return {"enable_two_batch_overlap": ov.enable_two_batch_overlap, "enable_single_batch_overlap": ov.enable_single_batch_overlap,
            "enable_pdmux": get_disagg().enable_pdmux, "published": how, "moe_runner_backend": str(get_moe_runner_backend())}


def official_configs() -> tuple:
    cfg = json.loads((MAN / "official/config.json").read_text())
    tc = cfg.get("text_config", cfg)
    q = json.loads((MAN / "official/hf_quant_config.json").read_text())["quantization"]
    return tc, q


def quant_config(q):
    from sglang.srt.layers.quantization.modelopt_quant import ModelOptFp4Config

    return ModelOptFp4Config(is_checkpoint_nvfp4_serialized=True, kv_cache_quant_algo=q.get("kv_cache_quant_algo"),
                             group_size=int(q["group_size"]), exclude_modules=list(q["exclude_modules"]))


class NoData(Exception):
    pass


class Scratch:
    """The fetcher's output: <scratch>/<item id>.bin appears atomically when complete. Read as raw bytes only."""

    def __init__(self):
        self.dir = Path(os.environ.get("RP_SCRATCH", "/nonexistent"))
        self.fetch = Path(os.environ.get("RP_FETCH_DIR", "/nonexistent"))
        plan = json.loads((MAN / "fetch_plan.json").read_text())
        self.items = {it["id"]: it for it in plan["items"]}

    def ready(self, iid: str) -> bool:
        return (self.dir / f"{iid}.bin").exists()

    def fetch_state(self) -> dict:
        try:
            return json.loads((self.fetch / "fetch_state.json").read_text())
        except Exception:  # noqa: BLE001
            return {}

    def finished(self) -> bool:
        """True once the fetcher can deliver nothing more (complete / stopped / aborted / exited)."""
        return (self.fetch / "FETCH_ABORT.json").exists() or (self.fetch / "fetcher.exitcode").exists() or \
            self.fetch_state().get("status") in ("complete", "stopped", "aborted")

    def wait(self, ids, deadline: float, out: Path, label: str) -> bool:
        while True:
            if all(self.ready(i) for i in ids):
                return True
            if self.finished() or time.time() > deadline:
                return all(self.ready(i) for i in ids)
            progress(out, f"wait:{label}")
            time.sleep(0.5)

    def load(self, iid: str, device=None):
        import torch

        it = self.items[iid]
        p = self.dir / f"{iid}.bin"
        n = it["end"] - it["start"]
        if p.stat().st_size != n:
            raise RuntimeError(f"{iid}: {p.stat().st_size} B on disk != planned {n}")
        t = torch.from_file(str(p), shared=False, size=n, dtype=torch.uint8)
        t = t.view(getattr(torch, DT[it["dtype"]])).reshape(it["shape"])
        return t.to(device) if device is not None else t


def stage_main(name: str, fn, a) -> int:
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    progress(out, f"cpu:{name}:start")
    res = {"stage": name, "started_utc": now()}
    try:
        res = fn(a, out, res)
        res["ended_utc"] = now()
        write_json(out / f"stage_{name}.json", res)
        progress(out, f"done:{name}")
        print(f"REALPROBE {name} done: verdict {res.get('verdict')}", flush=True)
        return 0
    except BaseException as exc:  # noqa: BLE001
        res.update(verdict="CRASH", error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc()[-6000:], ended_utc=now())
        write_json(out / f"stage_{name}.json", res)
        print(f"REALPROBE {name} CRASH: {type(exc).__name__}: {exc}", flush=True)
        traceback.print_exc()
        return 4


def nonfinite(t) -> int:
    import torch

    return int((~torch.isfinite(t.float())).sum())


# ---------------------------------------------------------------------------------------------- layers
def real_post_norm(w_bf16, eps: float, L: int):
    """The post-expert norm exactly as MuseSpark1xMoE builds it (bf16 model dtype; zero-centred gain, centre 'one'), then
    precompute_effective_weight() as post_load_weights() does before the quant hook runs."""
    import torch
    from sglang.srt.layers.muse_spark.muse_spark_layers import MuseSpark1xRMSNormWithInputScale  # V17-297: moved

    with torch.device(DEV):
        n = MuseSpark1xRMSNormWithInputScale(4096, eps=eps, has_weight=True, is_post_norm=True, zero_centered_gamma=True,
                                             post_norm_gain_center_type="one", residual_id=2 * L + 2)
    n = n.to(torch.bfloat16)
    with torch.no_grad():
        n.weight.copy_(w_bf16.to(device=DEV, dtype=torch.bfloat16))
    n.precompute_effective_weight()
    return n


def real_layer(qc, lo: int, tensors: dict, norm):
    """The REAL MuseSpark1xFp4Experts at EP offset lo (32 local of 256), its own create_weights; the rank's checkpoint
    slices copied into its native parameters as the model loader's _copy_expert_stack does."""
    import torch
    from sglang.srt.layers.muse_spark.muse_spark_fp4_moe import MuseSpark1xFp4Experts  # V17-297: moved

    with torch.device(DEV):
        layer = MuseSpark1xFp4Experts(num_experts=256, num_local_experts=32, local_expert_offset=lo, hidden_size=4096,
                                      intermediate_size=4096, top_k=8, quant_config=qc, params_dtype=torch.bfloat16)
    with torch.no_grad():
        for name, src in tensors.items():
            p = layer._parameters[name]
            if tuple(p.shape) != tuple(src.shape) or p.dtype != src.dtype:
                raise RuntimeError(f"{name}: checkpoint slice {src.dtype} {tuple(src.shape)} != parameter {p.dtype} {tuple(p.shape)}")
            p.data.copy_(src)
    layer.post_expert_norm = norm
    return layer


def build_of(defines) -> str:
    d = set(defines)
    if "-DOKC_PRMTSC=1" in d and "-DOKC_SC6W=1" in d:
        return "SC6"
    if "-DOKC_PRMTSC=1" in d:
        return "PRMT"
    return "LUT"


def byte_stats(*sfs) -> dict:
    """Scale-byte facts that decide the build: SC6 needs 0x40..0x7F, PRMT 0x08..0x7E (the module's own guards are also
    called by the caller); counts, min / max, sign / zero / NaN codes."""
    import torch

    hist = torch.zeros(256, dtype=torch.int64, device=sfs[0].device)
    for sf in sfs:
        hist += torch.bincount(sf.contiguous().view(torch.uint8).flatten().to(torch.int64), minlength=256)
    h = hist.cpu().tolist()
    nz = [i for i, c in enumerate(h) if c]
    return {"bytes": sum(h), "min": min(nz) if nz else None, "max": max(nz) if nz else None, "distinct": len(nz),
            "below_0x40": sum(h[:SC6_LO]), "outside_prmt": sum(h[:PRMT_LO]) + sum(h[PRMT_HI + 1:]),
            "negative_or_nan": sum(h[0x7F:]), "above_0x7f": sum(h[0x80:]), "zero": h[0]}


def norm_facts(M, norm) -> dict:
    import torch

    eff = norm._get_effective_weight().detach().to(torch.bfloat16).float()
    w = (eff - 1.0).to(torch.bfloat16)
    bad = (1.0 + w.float()) != eff
    return {"kernel_norm_weight_ok": M._kernel_norm_weight(norm) is not None, "inexact_elements": int(bad.sum()),
            "eff_abs_min": float(eff.abs().min()), "eff_min": float(eff.min()), "eff_max": float(eff.max()),
            "eps": float(norm.eps), "eps_ok": float(norm.eps) == M._POST_NORM_EPS, "dtype": str(norm.weight.dtype)}


def scale2_facts(gs13, gs2) -> dict:
    import torch

    r = (gs13[:, 1] / gs13[:, 0]).double()
    return {"gs13_finite_pos": bool(torch.isfinite(gs13).all() and (gs13 > 0).all()),
            "gs2_finite_pos": bool(torch.isfinite(gs2).all() and (gs2 > 0).all()),
            "gs13_min": float(gs13.min()), "gs13_max": float(gs13.max()), "gs2_min": float(gs2.min()), "gs2_max": float(gs2.max()),
            "up_over_gate": {"min": float(r.min()), "median": float(r.median()), "max": float(r.max()),
                             "equal_columns": int((gs13[:, 0] == gs13[:, 1]).sum())}}


# ---------------------------------------------------------------------------------------------- self-test replay
def replay_selftest(M, fast, ns, n_glob: int = 256) -> dict:
    """The module's FULL self-test (_self_test with full=True: _FULL_SIZES, the pooled T<8 rows, _ISOLATION_SIZES, the
    no-local batch), recomputed with the module's own input makers, oracle, kernel call and metrics, keeping every value
    in full precision next to its bound. M0d is bit-repeatable (MEASURED, qualification soak) and the inputs are seeded,
    so the recomputed summary string must equal the one the module logged (checked by the caller)."""
    import torch

    gs13, gs2 = fast.weights[2], fast.weights[5]
    eff = 1.0 + fast.weights[7].float()
    lo, dev = fast.local_start, fast.device
    gates, parts, small_o, small_r = [], [], [], []
    for t in M._FULL_SIZES:
        x, ids, tw = M._synthetic(t, n_glob, lo, 4242 + t, dev)
        g = {"label": f"T{t}", "T": t}
        if t == 128:
            local = ids - lo
            g["touched_local_experts"] = int(torch.unique(local[(local >= 0) & (local < M._LOCAL_EXPERTS)]).numel())
        ref = M._reference(ns, x, ids, tw, gs13, gs2, eff, lo)
        out = M._run(fast, x, ids, tw)
        g["nonfinite"] = nonfinite(out)
        g["batch"] = M._rel_l2(out, ref)
        g["row"] = float(M._row_rel(out, ref).max())
        if t < M._SMALL_T_ROWS:
            g["bounds"] = {"row": M._ROW_TOL}
            g["pass"] = g["nonfinite"] == 0 and g["row"] < M._ROW_TOL
            g["part"] = f"T{t}:r{g['row']:.1e}"
            parts.append(g["part"])
            small_o.append(out)
            small_r.append(ref)
        else:
            g["bounds"] = {"batch": M._SELFTEST_TOL, "row": M._ROW_TOL}
            g["pass"] = g["nonfinite"] == 0 and g["batch"] < M._SELFTEST_TOL and g["row"] < M._ROW_TOL
            g["part"] = f"T{t}:{g['batch']:.1e}/r{g['row']:.1e}"
            parts.append(g["part"])
        if t == 128:
            g["pass"] = g["pass"] and g["touched_local_experts"] == M._LOCAL_EXPERTS
        gates.append(g)
    o, r = torch.cat(small_o), torch.cat(small_r)
    pooled = M._rel_l2(o, r)
    gates.append({"label": f"T<{M._SMALL_T_ROWS} pooled", "rows": int(o.shape[0]), "batch": pooled,
                  "bounds": {"batch": M._POOLED_SMALL_TOL}, "pass": pooled < M._POOLED_SMALL_TOL,
                  "part": f"T<{M._SMALL_T_ROWS}x{o.shape[0]}:{pooled:.1e}"})
    parts.append(gates[-1]["part"])
    for t in M._ISOLATION_SIZES:
        x, ids, tw = M._isolation(t, n_glob, lo, 7000 + t, dev)
        ref = M._reference(ns, x, ids, tw, gs13, gs2, eff, lo)
        out = M._run(fast, x, ids, tw)
        blk = out.shape[0] // M._LOCAL_EXPERTS
        per = [M._rel_l2(out[e * blk:(e + 1) * blk], ref[e * blk:(e + 1) * blk]) for e in range(M._LOCAL_EXPERTS)]
        wi = max(range(M._LOCAL_EXPERTS), key=per.__getitem__)
        g = {"label": f"iso{t}", "T": t, "nonfinite": nonfinite(out), "batch": M._rel_l2(out, ref), "row": float(M._row_rel(out, ref).max()),
             "expert": per[wi], "worst_expert": wi, "bounds": {"batch": M._SELFTEST_TOL, "row": M._ROW_TOL, "expert": M._EXPERT_TOL}}
        g["pass"] = g["nonfinite"] == 0 and g["batch"] < M._SELFTEST_TOL and g["row"] < M._ROW_TOL and g["expert"] < M._EXPERT_TOL
        g["part"] = f"iso{t}:{g['batch']:.1e}/r{g['row']:.1e}/e{per[wi]:.1e}"
        parts.append(g["part"])
        gates.append(g)
    x, ids, tw = M._synthetic(8, n_glob, lo, 999, dev)
    local = (ids >= lo) & (ids < lo + M._LOCAL_EXPERTS)
    ids = torch.where(local, (ids + M._LOCAL_EXPERTS) % n_glob, ids)
    y = M._run(fast, x, ids, tw)
    any_local = bool(((ids >= lo) & (ids < lo + M._LOCAL_EXPERTS)).any())
    zero = (not any_local) and bool(y.float().abs().amax() == 0)
    gates.append({"label": "empty", "pass": zero, "local_ids": any_local, "max_abs": float(y.float().abs().amax()), "part": "empty:0"})
    parts.append("empty:0")
    for g in gates:
        hr = {}
        for k, b in (g.get("bounds") or {}).items():
            v = g.get(k)
            hr[k] = (b / v) if finite(v) and v > 0 else (math.inf if v == 0 else None)
        g["headroom"] = hr
    by = {g["label"]: g for g in gates}
    keys = [f"T{t}" for t in M._LAYER_SIZES] + [f"iso{t}" for t in M._ISOLATION_SIZES]
    short = " ".join([by[k]["part"] for k in keys] + ["empty:0"]) if all(k in by for k in keys) else None   # _LAYER_SIZES within _FULL_SIZES
    return {"gates": gates, "summary": " ".join(parts), "summary_short": short, "all_pass": all(g["pass"] for g in gates),
            "short_pass": all(by[k]["pass"] for k in SHORT_LABELS if k in by), "layer_sizes": list(M._LAYER_SIZES)}


def rebuild_fast(M, ns, norm, lo: int):
    """After a SELF-TEST fallback only (report only): the same FastMoe the module built before its self-test failed
    (same defines from the same bytes, same bank packer, same norm weight), so the failing gate can be measured."""
    s13, s2 = ns.gate_up_proj_weight_scale, ns.down_proj_weight_scale
    prmt = bool(M.PRMT_SCALES and M._scales_prmt_exact(s13, s2))
    sc6 = bool(prmt and M.SC6_WGS and M._sc6_ok(s13, s2))
    defines = M._kernel_defines(prmt=prmt, sc6=sc6)
    exts = tuple(M._load_kernel(d, time.monotonic() + M._BUILD_TIMEOUT_S) for d in defines)
    norm_w = M._kernel_norm_weight(norm)
    if norm_w is None:
        return None
    dev = ns.gate_up_proj.device
    return M.FastMoe(weights=M._build_weights(ns, sc6=sc6, norm_w=norm_w, sh=M._shared(dev)), local_start=lo, defines=defines,
                     exts=exts, post_expert_norm=norm, device=dev)


def hook_record(log_lines: list, give_up: list, hook_s: float, fast_defines, natives_freed) -> dict:
    """The facts of one real-hook call (round 3: the ONLY place these field names are written; the CPU control calls it)."""
    rec = {"hook_s": round(float(hook_s), 3), "log": list(log_lines)[-6:], "give_up": list(give_up)}
    rec["path"] = "FAST" if fast_defines is not None else "FALLBACK"
    if fast_defines is not None:
        rec["defines"] = [list(d) for d in fast_defines]
        builds = {build_of(d) for d in fast_defines}
        rec["build"] = builds.pop() if len(builds) == 1 else "MIXED:" + ",".join(sorted(builds))
        rec["selftest_logged"] = next((ln.split("self-test ", 1)[1] for ln in reversed(rec["log"]) if "fast path" in ln and "self-test " in ln), None)
        rec["natives_freed"] = list(natives_freed)
        line = next((ln for ln in reversed(rec["log"]) if "fast path" in ln), "")
        m = re.search(r"build ([0-9.]+)s, repack ([0-9.]+)s, test ([0-9.]+)s", line)
        rec["module_seconds"] = {"build": float(m.group(1)), "repack": float(m.group(2)), "test": float(m.group(3))} if m else None
    else:
        rec["reason"] = next((ln for ln in reversed(rec["log"]) if "stock Marlin" in ln), None)
    rec["oom"] = is_oom(rec.get("reason")) or any(is_oom(x) for x in rec["log"])
    return rec


def forward_record(T: int, y) -> dict:
    return {"T": int(T), "nonfinite": nonfinite(y), "shape": [int(v) for v in y.shape]}


def hook_layer(M, layer, keep_names) -> dict:
    """Run the REAL quant hook (MuseSparkNvFp4FusedMoEMethod.process_weights_after_loading -> _process_weights_for_marlin
    -> prepare_layer, or the stock Marlin repack on refusal) and record what happened."""
    import torch

    keep = {n: layer._parameters[n].data for n in keep_names}
    n0 = len(M._rp_log.lines)
    t0 = time.perf_counter()
    with torch.no_grad():
        layer.quant_method.process_weights_after_loading(layer)
    torch.cuda.synchronize()
    fast = layer.fast_moe
    rec = hook_record(M._rp_log.lines[n0:], list(M._GIVE_UP), time.perf_counter() - t0, fast.defines if fast is not None else None,
                      [n for n in keep_names if n not in layer._parameters])
    return rec, keep, fast


# ---------------------------------------------------------------------------------------------- Q5
SYNTH_DIR = Path("/tmp/rp_q5_synth")      # inside the container (its own /tmp): rank-sized synthetic tensors, raw bytes
SYNTH_KEYS = (("gate_up_proj", "w13"), ("gate_up_proj_weight_scale", "w13_sf"), ("gate_up_proj_weight_scale_2", "w13_gs2"),
              ("down_proj", "w2"), ("down_proj_weight_scale", "w2_sf"), ("down_proj_weight_scale_2", "w2_gs"))
Q5_MIN_FREE_GIB = 48.0     # round 2 (Sol RP-S4): 8 ranks x ~6 GiB CLAIMED upper bound each, checked before the race


def write_synthetic(B, d: Path) -> dict:
    """Round 2 (Sol RP-S4): the qualification's synthetic layer (board weights, real-format [E, 2] global scales; SC6-
    eligible bytes, the build real weights select) generated ONCE by the parent and written as raw bytes, so each rank
    holds one rank-sized copy (32 experts, 0.84 GiB) instead of generating the full 256-expert board (6.75 GiB each)."""
    import torch

    d.mkdir(parents=True, exist_ok=True)
    os.chmod(d, 0o755)
    w = B.layer_weights("board")
    idx = {}
    for name, k in SYNTH_KEYS:
        t = w[k].contiguous()
        if name.endswith("_scale_2"):
            t = t.float().contiguous()
        f = d / f"{name}.bin"
        t.view(torch.uint8).cpu().numpy().tofile(str(f))
        os.chmod(f, 0o644)
        idx[name] = {"dtype": str(t.dtype).replace("torch.", ""), "shape": list(t.shape), "bytes": t.numel() * t.element_size()}
    (d / "index.json").write_text(json.dumps(idx))
    os.chmod(d / "index.json", 0o644)
    del w
    B._BASE.clear()
    torch.cuda.empty_cache()
    return idx


def load_synthetic(d: Path) -> dict:
    import torch

    idx = json.loads((d / "index.json").read_text())
    t = {}
    for name, m in idx.items():
        x = torch.from_file(str(d / f"{name}.bin"), shared=False, size=m["bytes"], dtype=torch.uint8)
        t[name] = x.view(getattr(torch, m["dtype"])).reshape(m["shape"]).to(DEV)
    t["gate_up_proj_input_scale"] = torch.ones((32, 2), dtype=torch.float32, device=DEV)
    t["down_proj_input_scale"] = torch.ones((32,), dtype=torch.float32, device=DEV)
    return t


def stage_q5rank(a, out, res):
    import torch

    r = a.rank
    res.update(rank=r, pid=os.getpid(), t_start=time.time())
    B = m0box()
    res["env"] = pins_check(B)
    res["server_flags"] = publish_judge()
    M = fast_module(B)
    tc, q = official_configs()
    qc = quant_config(q)
    torch.set_grad_enabled(False)
    t = load_synthetic(SYNTH_DIR)
    norm = real_post_norm(torch.linspace(-0.4, 3.0, 4096).to(torch.bfloat16), float(tc["post_norm_eps"]), 1)
    layer = real_layer(qc, 32 * r, t, norm)
    del t
    (out / f"ready_{r}").write_text(now())   # the race barrier: every rank waits for GO, then all hooks start together
    t_wait = time.time()
    while not (out / "GO").exists():
        if time.time() - t_wait > a.budget_s:
            raise RuntimeError("q5rank: no GO from the parent")
        time.sleep(0.05)
    res["t_hook_start"] = time.time()
    rec, keep, fast = hook_layer(M, layer, B.NATIVES)
    res["t_hook_end"] = time.time()
    res.update(rec)
    res["module_file"] = M.__file__
    res["libraries"] = sorted({getattr(m, "__file__", None) for m in M._LOADED.values()})
    res["forwards"] = []
    if fast is not None:
        for tt in (1, 8, 32, 256):
            x, ids, tw = B.uniform_input(tt, 32 * r, 300 + tt)
            y = layer._forward_marlin(x, tw, ids, layer.post_expert_norm)
            torch.cuda.synchronize()
            res["forwards"].append(forward_record(tt, y))
    res["memory_gib"] = {"max_allocated": round(torch.cuda.max_memory_allocated() / 2**30, 3),
                         "max_reserved": round(torch.cuda.max_memory_reserved() / 2**30, 3)}
    res["t_end"] = time.time()
    q5_rank_finalize(res)
    write_json(out / f"rank_{r}.json", res)
    return res


def q5_rank_finalize(res: dict) -> dict:
    """A rank's derived fields (round 3: one builder, also called by the CPU control)."""
    res["oom"] = bool(res.get("oom")) or is_oom(res.get("reason")) or is_oom(res.get("error")) or any(is_oom(x) for x in res.get("log") or [])
    res["verdict"] = "OK" if (res.get("path") == "FAST" and not res.get("give_up")) else "NOT FAST"
    return res


def mem_record(total: int, used0: int, free0: int, peak: int, samples: int) -> dict:
    g = 2**30
    return {"total_gib": round(total / g, 2), "used_before_gib": round(used0 / g, 2), "free_before_gib": round(free0 / g, 2),
            "peak_used_gib": round(peak / g, 2), "peak_over_baseline_gib": round((peak - used0) / g, 2), "samples": int(samples)}


def q5_parent_finalize(res: dict) -> dict:
    """The parent's derived fields from its rank records (round 3: one builder, also called by the CPU control)."""
    ranks = res["ranks"]
    res["oom_ranks"] = [r["rank"] for r in ranks if r.get("oom") or is_oom(r.get("error")) or is_oom(r.get("reason"))]
    libs = sorted({lib for r in ranks for lib in (r.get("libraries") or []) if lib})
    res["libraries"] = libs
    res["libraries_under_build_root"] = bool(libs) and all(str(x).startswith(str(res["build_root"])) for x in libs)
    res["builds_selected"] = sorted({str(r.get("build")) for r in ranks})
    ok = (len(ranks) == 8 and all(r.get("rc") == 0 and r.get("verdict") == "OK" for r in ranks)
          and all(f.get("nonfinite") == 0 for r in ranks for f in r.get("forwards", ()))
          and all(len(r.get("forwards", ())) == 4 for r in ranks))
    res["build_failure_ranks"] = [r["rank"] for r in ranks if r.get("give_up") or r.get("rc") != 0 or
                                  any("extension build" in str(ln) or "build/load" in str(ln) for ln in (r.get("log") or []))]
    res["verdict"] = "PASS" if ok and not res["build_failure_ranks"] else "FAIL"
    return res


class MemPoll:
    """NVML device memory used (all processes), polled every 0.25 s: the MEASURED 8-rank peak (Sol RP-S4)."""

    def __init__(self):
        import threading

        import pynvml
        pynvml.nvmlInit()
        self.nv, self.h = pynvml, pynvml.nvmlDeviceGetHandleByIndex(0)
        info = pynvml.nvmlDeviceGetMemoryInfo(self.h)
        self.total, self.free0, self.used0 = info.total, info.free, info.used
        self.peak, self.samples, self.stop = info.used, 0, threading.Event()
        self.th = threading.Thread(target=self._run, daemon=True)
        self.th.start()

    def _run(self):
        while not self.stop.wait(0.25):
            try:
                u = self.nv.nvmlDeviceGetMemoryInfo(self.h).used
            except Exception:  # noqa: BLE001
                continue
            self.peak, self.samples = max(self.peak, u), self.samples + 1

    def done(self) -> dict:
        self.stop.set()
        self.th.join(timeout=2)
        return mem_record(self.total, self.used0, self.free0, self.peak, self.samples)


def stage_q5nonroot(a, out, res):
    """Round 2 (T3 decision 8, Sol RP-S7, Kimi R4), REPORT ONLY: one prepare_layer as a NON-root user whose default torch
    extension directory is unwritable (the launcher runs this process as the host user with HOME=/nonexistent): does the
    module fall back, stall or crash, and how long does it take. It shares nothing with later stages (it runs last)."""
    import torch

    res["process"] = {"uid": os.getuid(), "gid": os.getgid(), "HOME": os.environ.get("HOME"), "build_root": default_build_root()}
    B = m0box()
    res["env"] = pins_check(B)
    res["server_flags"] = B.publish_config()
    M = fast_module(B)
    tc, _ = official_configs()
    torch.set_grad_enabled(False)
    if not (SYNTH_DIR / "index.json").exists():
        res.update(verdict="REPORT", outcome="NOT RUN (no synthetic layer from q5build)")
        return res
    t = load_synthetic(SYNTH_DIR)
    w = {k: t[n] for n, k in SYNTH_KEYS}
    norm = real_post_norm(torch.linspace(-0.4, 3.0, 4096).to(torch.bfloat16), float(tc["post_norm_eps"]), 1)
    layer = B.make_layer(w, 0, norm)
    progress(out, "gpu:q5nonroot:prepare")
    t0 = time.monotonic()
    fast = M.prepare_layer(layer, group_size=16)
    res["seconds"] = round(time.monotonic() - t0, 2)
    res["log"] = M._rp_log.lines[-4:]
    res["give_up"] = list(M._GIVE_UP)
    res["outcome"] = "FAST (the build dir was writable after all)" if fast is not None else "FALLBACK to stock"
    res["verdict"] = "REPORT"
    return res


def default_build_root() -> str:
    import torch.utils.cpp_extension as ce

    try:
        return ce.get_default_build_root()
    except Exception as exc:  # noqa: BLE001
        return f"unavailable: {type(exc).__name__}: {exc}"


def tree_listing(root: Path, limit: int = 400) -> dict:
    files, total = [], 0
    if not root.exists():
        return {"exists": False}
    for p in sorted(root.rglob("*")):
        if p.is_file():
            s = p.stat().st_size
            total += s
            if len(files) < limit:
                files.append([str(p), s, oct(p.stat().st_mode & 0o777), p.stat().st_uid])
    return {"exists": True, "files": files, "n_files": sum(1 for p in root.rglob("*") if p.is_file()), "bytes": total,
            "owner_uid": root.stat().st_uid}


def written_since(marker: Path, limit: int = 300) -> dict:
    """Every regular file on the container's root filesystem (bind mounts excluded by -xdev) newer than the marker."""
    r = subprocess.run(["find", "/", "-xdev", "-newer", str(marker), "-type", "f", "-not", "-path", "/proc/*", "-not", "-path", "/sys/*"],
                       capture_output=True, text=True, timeout=300)
    paths = [p for p in r.stdout.splitlines() if p and p != str(marker)]
    agg = {}
    for p in paths:
        k = "/".join(p.split("/")[:5])
        try:
            s = os.path.getsize(p)
        except OSError:
            s = 0
        a = agg.setdefault(k, [0, 0])
        a[0] += 1
        a[1] += s
    return {"n": len(paths), "by_prefix": {k: {"files": v[0], "bytes": v[1]} for k, v in sorted(agg.items())}, "sample": paths[:limit],
            "find_rc": r.returncode}


def stage_q5build(a, out, res):
    B = m0box()
    res["env"] = pins_check(B)
    res["process"] = {"uid": os.getuid(), "gid": os.getgid(), "user": pwd.getpwuid(os.getuid()).pw_name, "cwd": os.getcwd(),
                      "nproc": os.cpu_count()}
    res["env_vars"] = {k: os.environ.get(k) for k in ("HOME", "USER", "TORCH_EXTENSIONS_DIR", "MAX_JOBS", "TRITON_CACHE_DIR",
                                                      "XDG_CACHE_HOME", "PYTHONPATH", "CUDA_HOME", "TORCH_CUDA_ARCH_LIST",
                                                      "PYTHONDONTWRITEBYTECODE", "CUDA_VISIBLE_DEVICES")}
    res["judge_default_env"] = all(os.environ.get(k) is None for k in ("TORCH_EXTENSIONS_DIR", "MAX_JOBS", "TRITON_CACHE_DIR"))
    res["build_root"] = default_build_root()
    tools = {}
    for tool in ("nvcc", "ninja", "c++"):
        p = shutil.which(tool)
        v = None
        if p:
            try:
                v = subprocess.run([p, "--version"], capture_output=True, text=True, timeout=60).stdout.strip().splitlines()[-1]
            except Exception as exc:  # noqa: BLE001
                v = f"{type(exc).__name__}"
        tools[tool] = {"path": p, "version": v}
    res["tools"] = tools
    res["build_root_before"] = tree_listing(Path(res["build_root"])) if not str(res["build_root"]).startswith("unavailable") else None
    marker = Path("/tmp/realprobe_q5_marker")
    marker.write_text(now())
    time.sleep(1.1)
    deadline = time.time() + a.budget_s
    progress(out, "gpu:q5build:synthetic")
    res["synthetic"] = write_synthetic(B, SYNTH_DIR)
    import torch

    torch.cuda.empty_cache()
    mem = MemPoll()
    res["memory_gate"] = {"free_gib": round(mem.free0 / 2**30, 2), "need_gib": Q5_MIN_FREE_GIB}
    if mem.free0 / 2**30 < Q5_MIN_FREE_GIB:
        res["memory"] = mem.done()
        res.update(ranks=[], verdict="NOT RUN (insufficient free device memory for 8 ranks)")
        return res
    progress(out, "gpu:q5build:ranks")
    t0 = time.time()
    procs = []
    for r in range(8):
        lf = open(out / f"rank_{r}.log", "w")
        procs.append((r, subprocess.Popen([sys.executable, "-u", str(Path(__file__)), "q5rank", "--rank", str(r), "--out", str(out)],
                                          stdout=lf, stderr=subprocess.STDOUT), lf))
    while time.time() < deadline and sum((out / f"ready_{r}").exists() for r in range(8)) < 8 and all(p.poll() is None for _, p, _ in procs):
        time.sleep(0.1)
    res["ready_ranks"] = sorted(r for r in range(8) if (out / f"ready_{r}").exists())
    res["t_go"] = time.time()
    (out / "GO").write_text(now())   # every rank that reached the barrier starts its hook now: the build race
    res["ranks"] = []
    for r, p, lf in procs:
        try:
            rc = p.wait(timeout=max(1.0, deadline - time.time()))
        except subprocess.TimeoutExpired:
            p.kill()
            rc = "TIMEOUT"
            # a killed rank's build child runs in its own session: stop it (and its compiler) so no later stage waits on
            # torch's build lock behind an orphan
            if shutil.which("pkill"):
                subprocess.run(["pkill", "-9", "-f", "msfm_build_child|ninja|nvcc|cicc|ptxas"], capture_output=True)
        lf.close()
        rj = out / f"rank_{r}.json"
        rec = json.loads(rj.read_text()) if rj.exists() else {"rank": r}
        rec["rc"] = rc
        rec.setdefault("verdict", "NO RECORD")
        if rec.get("t_start"):
            rec["wall_s"] = round(rec.get("t_end", time.time()) - t0, 2)
            rec["hook_wall_s"] = round(rec.get("t_hook_end", time.time()) - rec.get("t_hook_start", t0), 2) if rec.get("t_hook_start") else None
        res["ranks"].append(rec)
    res["ranks_wall_s"] = round(time.time() - t0, 2)
    res["memory"] = mem.done()
    res["build_root_after"] = tree_listing(Path(res["build_root"])) if not str(res["build_root"]).startswith("unavailable") else None
    progress(out, "cpu:q5build:listing")
    res["written_since_marker"] = written_since(marker)
    return q5_parent_finalize(res)


def stock_call_record(T: int, first_s: float, second_s: float, nf: int) -> dict:
    return {"T": int(T), "first_s": float(first_s), "second_s": float(second_s), "nonfinite": int(nf)}


def stage_stockwarm(a, out, res):
    """Report only: stock Marlin's first calls (its JIT) in the same default environment, so Q3 / Q4 find it warm; the
    cold first-call time is itself a judge-default startup datum (the qualification MEASURED 214.9 s at T1 with fresh
    custom cache dirs)."""
    import torch

    B = m0box()
    res["env"] = pins_check(B)
    B.publish_config()
    w = B.layer_weights("board")
    norm = B.make_norm(w["post_norm_w"])
    eff = norm._get_effective_weight().detach().to(torch.bfloat16)
    progress(out, "gpu:stockwarm")
    t0 = time.perf_counter()
    stock = B.marlin_stock(w, eff, 96)
    torch.cuda.synchronize()
    res["prepare_s"] = round(time.perf_counter() - t0, 2)
    res["calls"] = []
    for t in (1, 4, 8, 16, 24, 32, 64, 128, 256):
        x, ids, tw = B.serving_input(t, 96, 5 + t)
        times = []
        for _ in range(2):
            t1 = time.perf_counter()
            y = stock(x, ids, tw)
            torch.cuda.synchronize()
            times.append(round(time.perf_counter() - t1, 6))   # round 3: us resolution (a warm T1 call is ~0.1 ms)
        res["calls"].append(stock_call_record(t, times[0], times[1], nonfinite(y)))
    res["total_s"] = round(time.perf_counter() - t0, 2)
    res["verdict"] = "REPORT"
    return res


# ---------------------------------------------------------------------------------------------- Q1
def load_small(S, L: int) -> dict:
    return {s: S.load(f"L{L}.{s}") for s in SMALL}


def rank_tensors(S, L: int, r: int, small: dict) -> dict:
    lo = 32 * r
    t = {s: S.load(f"L{L}.r{r}.{s}") for s in BIG}
    t["gate_up_proj_weight_scale_2"] = small["gate_up_proj_weight_scale_2"][lo:lo + 32].contiguous()
    t["down_proj_weight_scale_2"] = small["down_proj_weight_scale_2"][lo:lo + 32].contiguous()
    t["gate_up_proj_input_scale"] = small["gate_up_proj_input_scale"][lo:lo + 32].contiguous()
    t["down_proj_input_scale"] = small["down_proj_input_scale"][lo:lo + 32].contiguous()
    return t


def is_oom(text) -> bool:
    t = str(text or "").lower()
    return "out of memory" in t or "outofmemoryerror" in t or "cuda_error_out_of_memory" in t


def define_key(M, ns, dev_index: int) -> tuple:
    """The module's _FULL_TEST_PASSED key for these bytes: (device index, main defines, small defines) (M._prepare)."""
    s13, s2 = ns.gate_up_proj_weight_scale, ns.down_proj_weight_scale
    prmt = bool(M.PRMT_SCALES and M._scales_prmt_exact(s13, s2))
    sc6 = bool(prmt and M.SC6_WGS and M._sc6_ok(s13, s2))
    return (dev_index, *M._kernel_defines(prmt=prmt, sc6=sc6))


def key_json(k) -> list:
    return [k[0], list(k[1]), list(k[2])]


def q1_record(L: int, r: int, *, norm: dict, scale_bytes: dict, prmt_exact: bool, sc6_ok: bool, scale_2: dict, guards: dict,
              own_key: tuple, seed: dict, hook: dict, replay, forwards: list, extra: dict = None) -> dict:
    """One Q1 item (round 3: the ONLY place its field names are written; the CPU control calls it). `seed` holds the
    module state this rank's serving process would have here: the define keys every earlier SAMPLED layer of this rank
    passed with (serving order 1, 2, 31, 59), and whether every earlier layer was sampled (history_complete)."""
    rec = {"layer": L, "rank": r, "offset": 32 * r, "utc": now(), "norm": norm, "scale_bytes": scale_bytes,
           "bytes_prmt_exact": bool(prmt_exact), "bytes_sc6_ok": bool(sc6_ok),
           "expected_build": "SC6" if prmt_exact and sc6_ok else ("PRMT" if prmt_exact else "LUT"), "scale_2": scale_2, "guards": guards,
           "own_key": key_json(own_key), "seed_keys": [key_json(k) for k in seed["keys"]], "admission_seed": seed["why"],
           "history": {"sampled_lower": list(seed["sampled_lower"]), "complete": bool(seed["history_complete"])}}
    rec["admission_expected"] = "full" if L == Q1_FIRST or rec["own_key"] not in rec["seed_keys"] else "short"
    rec.update(hook)
    rec["admission_mode"] = ("full" if "T<" in str(rec.get("selftest_logged")) else "short") if rec["path"] == "FAST" else rec["admission_expected"]
    if replay is not None:
        rec["replay"] = replay
        rec["forced_full_pass"] = bool(replay["all_pass"])
        if rec["path"] == "FAST":
            want = replay["summary"] if rec["admission_mode"] == "full" else replay["summary_short"]
            rec["replay_matches_module_log"] = want == rec.get("selftest_logged")
    if rec["path"] == "FAST":
        rec["forwards"] = list(forwards)
    rec.update(extra or {})
    return rec


def q1_item(B, M, qc, tc, L: int, r: int, t: dict, small: dict, seed: dict) -> dict:
    """One (layer, rank) through the REAL class and hook in SERVING's admission mode (round 3, Sol RP2-S3): the module's
    _FULL_TEST_PASSED holds exactly the define keys this rank's earlier sampled layers passed with (processed in serving
    order), so the module runs whichever sweep serving would run given that history; then the full sweep is recomputed
    in full precision on the same FastMoe (or, after a self-test fallback, on the FastMoe the module built before it)."""
    import torch

    lo = 32 * r
    norm = real_post_norm(small["post_expert_norm.weight"], float(tc["post_norm_eps"]), L)
    layer = real_layer(qc, lo, t, norm)
    keep_ns = types.SimpleNamespace(**{n: layer._parameters[n].data for n in B.NATIVES})
    s13, s2 = keep_ns.gate_up_proj_weight_scale, keep_ns.down_proj_weight_scale
    facts = dict(norm=norm_facts(M, norm), scale_bytes=byte_stats(s13, s2), prmt_exact=bool(M._scales_prmt_exact(s13, s2)),
                 sc6_ok=bool(M._sc6_ok(s13, s2)), scale_2=scale2_facts(keep_ns.gate_up_proj_weight_scale_2, keep_ns.down_proj_weight_scale_2),
                 guards={"check_layer": M._check_layer(layer, 16), "serving_mode": M._check_serving_mode(), "use_marlin": bool(layer.use_marlin)})
    own_key = define_key(M, keep_ns, layer.gate_up_proj.device.index)   # exactly M._prepare's key: (dev.index, *defines)
    M._FULL_TEST_PASSED.clear()
    M._FULL_TEST_PASSED.update(seed["keys"])
    M._GIVE_UP.clear()
    hook, keep, fast = hook_layer(M, layer, B.NATIVES)
    replay, forwards, extra = None, [], {}
    if fast is not None:
        replay = replay_selftest(M, fast, keep_ns)
        for tt in (1, 8, 256):
            x, ids, tw = B.uniform_input(tt, lo, 500 + tt)
            y = layer._forward_marlin(x, tw, ids, layer.post_expert_norm)
            torch.cuda.synchronize()
            forwards.append(forward_record(tt, y))
    elif hook.get("reason") and "self-test" in str(hook["reason"]) and not hook["give_up"]:
        try:   # the failing gate and whether serving's short gates also fail (the summary decides B3 vs conditional)
            f2 = rebuild_fast(M, keep_ns, norm, lo)
            if f2 is not None:
                replay = replay_selftest(M, f2, keep_ns)
                extra["replay_note"] = "fallback item: the FastMoe the module built before its self-test, rebuilt for the gates"
                del f2
        except Exception as exc:  # noqa: BLE001
            extra["replay_error"] = f"{type(exc).__name__}: {exc}"
    rec = q1_record(L, r, own_key=own_key, seed=seed, hook=hook, replay=replay, forwards=forwards, extra=extra, **facts)
    del layer, keep, fast, keep_ns, norm
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    return rec


def q1_seed(L: int, r: int, done: dict) -> dict:
    """The serving state of rank r at layer L from this rank's already processed sampled layers (`done`: layer -> (path,
    key)). Keys only accumulate (M._prepare adds every key whose full sweep passed). History is complete only when every
    layer 1..L-1 was sampled and processed (here: layer 2 after layer 1); otherwise unsampled layers could have cached
    further keys (or latched _GIVE_UP: not modelled, stated in PREREG_v3)."""
    lower = sorted(l for l in done if l < L)
    keys = []
    for l in lower:
        path, key = done[l]
        if path == "FAST" and key is not None and key not in keys:
            keys.append(key)
    complete = all(l in done for l in range(1, L))
    why = ("layer 1: the full first-layer sweep" if L == Q1_FIRST else
           f"keys passed on this rank's sampled layers {lower}; history {'complete' if complete else 'INCOMPLETE (unsampled earlier layers)'}")
    return {"keys": keys, "why": why, "sampled_lower": lower, "history_complete": complete}


def stage_q1(a, out, res):
    import torch

    B = m0box()
    res["env"] = pins_check(B)
    res["server_flags"] = publish_judge()
    M = fast_module(B)
    tc, q = official_configs()
    qc = quant_config(q)
    torch.set_grad_enabled(False)
    S = Scratch()
    deadline = time.time() + a.budget_s
    res.update(layers=list(Q1_LAYERS), ranks=list(RANKS), items=[], arm_a=list(M._arm_a()),
               module_gates={k: getattr(M, k) for k in ("_SELFTEST_TOL", "_ROW_TOL", "_EXPERT_TOL", "_POOLED_SMALL_TOL", "_SMALL_T_ROWS")},
               full_sizes=list(M._FULL_SIZES), layer_sizes=list(M._LAYER_SIZES), isolation_sizes=list(M._ISOLATION_SIZES))
    write_json(out / "stage_q1.json", res)
    done = {r: {} for r in RANKS}   # rank -> {layer: (path, key)}: the serving history the next sampled layer sees
    for L in Q1_LAYERS:   # serving order 1, 2, 31, 59 (the fetch plan delivers them in this order too)
        if not S.wait([f"L{L}.{s}" for s in SMALL], deadline, out, f"L{L}.small"):
            res["items"] += [{"layer": L, "rank": r, "path": "NO DATA", "why": "small tensors not fetched"} for r in RANKS]
            write_json(out / "stage_q1.json", res)
            continue
        small = load_small(S, L)
        for r in RANKS:
            ids = [f"L{L}.r{r}.{s}" for s in BIG]
            if time.time() > deadline:
                res["items"].append({"layer": L, "rank": r, "path": "NO TIME", "why": "the stage's internal deadline passed"})
                write_json(out / "stage_q1.json", res)
                continue
            if not S.wait(ids, deadline, out, f"L{L}.r{r}"):
                res["items"].append({"layer": L, "rank": r, "path": "NO DATA", "why": "expert slices not fetched in time"})
                write_json(out / "stage_q1.json", res)
                continue
            seed = q1_seed(L, r, done[r])
            progress(out, f"gpu:q1:L{L}.r{r}")
            try:   # an exception is recorded (path ERROR = a B1 blocker in the summary) and the next item still runs
                t = rank_tensors(S, L, r, small)
                rec = q1_item(B, M, qc, tc, L, r, t, small, seed)
                del t
            except Exception as exc:  # noqa: BLE001
                rec = {"layer": L, "rank": r, "path": "ERROR", "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()[-4000:],
                       "oom": is_oom(exc)}
                try:
                    torch.cuda.synchronize()
                    torch.cuda.empty_cache()
                except Exception as exc2:  # noqa: BLE001
                    rec["cuda_after"] = f"{type(exc2).__name__}: {exc2}"
            k = rec.get("own_key")
            done[r][L] = (rec["path"], (k[0], tuple(k[1]), tuple(k[2])) if k and rec["path"] == "FAST" else None)
            res["items"].append(rec)
            write_json(out / "stage_q1.json", res)
            print(f"Q1 L{L} r{r}: {rec['path']} {rec.get('build', rec.get('reason') or rec.get('error'))} mode {rec.get('admission_mode')} "
                  f"hook {rec.get('hook_s')}s replay={rec.get('replay_matches_module_log')} forced_full_pass={rec.get('forced_full_pass')}", flush=True)
    res["verdict"] = q1_stage_verdict(res["items"])
    return res


def q1_stage_verdict(items: list) -> str:
    done = [i for i in items if i.get("path") in ("FAST", "FALLBACK")]
    return "COMPLETE" if len(done) == len(Q1_LAYERS) * len(RANKS) else "INCOMPLETE"


# ---------------------------------------------------------------------------------------------- Q3
def front_end(B, fr: dict, fam: str, T: int, L: int, tc: dict) -> tuple:
    """Round 2 (T3 decision 5, Sol RP-S5, Kimi R2): the MoE input and routing a real rank computes, from a stream proxy,
    through the layer's REAL weights and SGLang's OWN code wherever the probe can run it:
      - pre-FFN norm: the real MuseSpark1xRMSNorm on the BF16 stream -> the BF16 FFN input h (the fused attention
        boundary's torch reference does exactly this; its post-attention norm + residual gate are NOT reproduced: the
        proxy stands for the stream after them);
      - router input / logits: serving's own width rule (MuseSpark1xMoE._forward_experts: use_split2 = router_in_fp32 and
        _use_split_bf16_router(T) and an FP32 router weight and a BF16 h): T <= 8 the real MuseSpark1xRouter.forward on
        h.float() (FP32 F.linear); T > 8 on SM90 MuseSpark1xRouter.forward_split2(h) (BF16 hi + lo GEMMs, FP32 accumulate);
      - routing: SGLang's FusedMuseSparkRouting with the layer's correction bias, output_multiplier, routed_scaling_factor
        and eps 1e-15, through its own PyTorch reference path forward_native (the same math as its JIT kernel; the JIT
        build is not paid here; top-k ties may order differently);
      - pre-expert projection: SGLang's bf16_gemm_dispatch after its own initialize_bf16_gemm_config() (on SM90 with the
        judge's default backend 'auto' that is torch F.linear, i.e. cuBLAS, as in serving);
      - pre-expert norm: the real MuseSpark1xRMSNorm, as MuseSpark1xFp4Experts._forward_marlin applies it.
    Stream proxy: 'R' = isotropic Gaussian rows (seeded), 'E' = real token-embedding rows 20000..20255 (the layer-0
    stream). Neither is a real layer-L activation; routing density is whatever the real router gives on these proxies."""
    import torch
    import torch.nn.functional as F

    g = torch.Generator(device=DEV).manual_seed(100_000 * L + 1000 * T + (1 if fam == "R" else 2))
    if fam == "R":
        s = torch.randn((T, 8192), generator=g, device=DEV, dtype=torch.float32)
    else:
        s = fr["embed"][:T].float()
    # round 3 (Kimi R2-2): SGLang's boundary normalises the FP32 residual stream and rounds the OUTPUT to BF16 once
    h = F.rms_norm(s.float(), (8192,), fr["pre_ff"]._get_effective_weight().float(), fr["pre_ff"].eps).to(torch.bfloat16)
    gate = fr["gate"]
    use_split2 = bool(fr["split_rule"](h.shape[0]) and gate.weight.dtype == torch.float32 and h.dtype in (torch.bfloat16, torch.float16))
    logits = gate.forward_split2(h) if use_split2 else gate(h.float())
    tw, ids = fr["routing"].forward_native(None, logits, 8, True)
    e = fr["gemm"](h, fr["pre_proj"], None)
    x = fr["pre_norm"](e).to(torch.bfloat16).contiguous()
    fr.setdefault("router_paths", {})[(fam, T)] = "split2 (BF16 hi+lo)" if use_split2 else "fp32 F.linear on bf16(h).float()"
    return x, ids.to(torch.int32).contiguous(), tw.float().contiguous()


def load_front(S, L: int, tc: dict) -> dict:
    import torch
    from sglang.kernels.ops.muse_spark_v12.fused_muse_spark_routing import FusedMuseSparkRouting
    from sglang.srt.layers.muse_spark_layers import MuseSpark1xRMSNorm
    from sglang.srt.layers.quantization.unquant import bf16_gemm_dispatch, get_bf16_gemm_backend, initialize_bf16_gemm_config
    from sglang.srt.models.muse_spark import MuseSpark1xRouter, _use_split_bf16_router

    def norm(w, dim):
        with torch.device(DEV):
            n = MuseSpark1xRMSNorm(dim, eps=float(tc["rms_norm_eps"]), has_weight=True, zero_centered_gamma=True, residual_id=2 * L + 2)
        n = n.to(torch.bfloat16)
        with torch.no_grad():
            n.weight.copy_(w.to(DEV))
        n.precompute_effective_weight()
        return n
    with torch.device(DEV):
        gate = MuseSpark1xRouter(8192, 256, dtype=torch.float32)
    with torch.no_grad():
        gate.weight.copy_(S.load(f"L{L}.gate.weight", DEV).float())
        gate.e_score_correction_bias.copy_(S.load(f"L{L}.gate.e_score_correction_bias", DEV).float())
    initialize_bf16_gemm_config()
    routing = FusedMuseSparkRouting(expert_bias=gate.e_score_correction_bias, route_scale=float(tc["routed_scaling_factor"]),
                                    router_output_multiplier=float(tc["output_multiplier"]), router_score_division_eps=1e-15)
    fr = {"pre_ff": norm(S.load(f"L{L}.pre_feedforward_layernorm.weight"), 8192), "gate": gate, "routing": routing,
          "split_rule": _use_split_bf16_router, "gemm": bf16_gemm_dispatch, "gemm_backend": str(get_bf16_gemm_backend()),
          "pre_proj": S.load(f"L{L}.pre_expert_proj.weight", DEV), "pre_norm": norm(S.load(f"L{L}.pre_expert_norm.weight"), 4096),
          "embed": S.load("embed.r20000-20256", DEV)}
    return fr


def stock_aa_keep(B, stock_a, stock_b, x, ids, tw):
    """The qualification's stock A/A arm (m0_box.stock_aa: one prepared Marlin copy run twice, a second prepared copy), keeping
    all three outputs for the full-layer sums."""
    a1 = stock_a(x, ids, tw)
    a2 = stock_a(x, ids, tw)
    b = stock_b(x, ids, tw)
    return a1, a2, b


def q3_case_record(B, fam: str, T: int, y, a1, a2, bb, o, ids, lo: int) -> dict:
    """One per-rank Q3 width case (round 3: the ONLY place its field names are written; the CPU control calls it)."""
    local = (ids >= lo) & (ids < lo + 32)
    routed = local.any(-1)
    c = cmp_case(B, y, a1, a2, bb, o, "std", routed)
    c.update(case=f"{fam}{T}", family=fam, T=int(T), cls="std", local_routes=int(local.sum()), tokens_routed=int(routed.sum()))
    return c


def q3_iso_record(B, t_iso: int, y, a1, a2, bb, o) -> dict:
    c = cmp_case(B, y, a1, a2, bb, o, "iso", None)
    c.update(case=f"iso{t_iso}R", family="R", T=int(t_iso), cls="iso")
    return c


def q3_sum_record(B, L: int, fam: str, T: int, s: dict) -> dict:
    """The eight-rank sum of one width case (FP32 sum of the ranks' BF16 partials, one BF16 rounding)."""
    import torch

    y, a1, a2, bb = (s[k].to(torch.bfloat16) for k in ("m0d", "a1", "a2", "b"))
    o = s["oracle"].to(torch.bfloat16) if s["oracle"] is not None else None
    c = cmp_case(B, y, a1, a2, bb, o, "std", None)
    c.update(layer=L, case=f"{fam}{T}", family=fam, T=int(T), cls="sum", ranks=list(s["ranks"]))
    return c


def cmp_case(B, y, a1, a2, b, o, cls: str, routed) -> dict:
    pairs = ((a2, a1), (b, a1))
    c = {"nonfinite": {"m0d": nonfinite(y), "stock_a1": nonfinite(a1), "stock_a2": nonfinite(a2), "stock_b": nonfinite(b)},
         "vs_marlin": B.rel(y, a1), "row_vs_marlin": float(B.row_rel(y, a1).max()), "marlin_bit_equal": B.bit_equal(y, a1),
         "max_abs_vs_marlin": B.max_abs(y, a1)}
    aa = {"batch": B.worst(B.rel(p, q) for p, q in pairs), "row": B.worst(float(B.row_rel(p, q).max()) for p, q in pairs),
          "bit": min(B.bit_equal(p, q) for p, q in pairs), "max_abs": B.worst(B.max_abs(p, q) for p, q in pairs)}
    if routed is not None and int(routed.sum()) > 0:
        c["marlin_bit_equal_routed_rows"] = B.bit_equal(y[routed], a1[routed])
        aa["bit_routed_rows"] = min(B.bit_equal(p[routed], q[routed]) for p, q in pairs)
    if cls == "iso":
        c["expert_vs_marlin"] = B.worst(B.expert_rel(y, a1))
        aa["expert"] = B.worst(B.worst(B.expert_rel(p, q)) for p, q in pairs)
    c["stock_aa"] = aa
    c["gap_over_aa"] = {k: (c[v] / aa[k] if finite(aa.get(k)) and aa[k] > 0 else None)
                        for k, v in (("batch", "vs_marlin"), ("row", "row_vs_marlin"), ("expert", "expert_vs_marlin")) if v in c and k in aa}
    c["qualification_band"] = B.stock_bounds(aa)   # reference only: Q3 has no threshold (PREREG)
    if o is not None:
        c.update(vs_oracle=B.rel(y, o), row_vs_oracle=float(B.row_rel(y, o).max()), oracle_vs_marlin=B.rel(a1, o),
                 row_oracle_vs_marlin=float(B.row_rel(a1, o).max()))
    return c


def stage_q3(a, out, res):
    import torch

    B = m0box()
    res["env"] = pins_check(B)
    res["server_flags"] = B.publish_config()
    M = fast_module(B)
    tc, _ = official_configs()
    torch.set_grad_enabled(False)
    S = Scratch()
    deadline = time.time() + a.budget_s
    res.update(layers=list(Q1_LAYERS), T=list(Q3_T), families=list(Q3_FAMILIES), oracle_T=list(Q3_ORACLE_T), items=[], layer_sums=[],
               input_note=front_end.__doc__)
    for L in Q1_LAYERS:
        need = [f"L{L}.{s}" for s in SMALL] + [f"L{L}.{s}" for s in FRONT] + ["embed.r20000-20256"]
        if not S.wait(need, deadline, out, f"q3:L{L}.front"):
            res["items"].append({"layer": L, "status": "NO DATA", "why": "front-end / small tensors not fetched"})
            write_json(out / "stage_q3.json", res)
            continue
        progress(out, f"gpu:q3:L{L}.inputs")
        small = load_small(S, L)
        fr = load_front(S, L, tc)
        inputs = {(fam, T): front_end(B, fr, fam, T, L, tc) for fam in Q3_FAMILIES for T in Q3_T}
        res.setdefault("front_end", {})[str(L)] = {"router_paths": {f"{f}{t}": v for (f, t), v in fr["router_paths"].items()},
                                                 "bf16_gemm_backend": fr["gemm_backend"], "routing": "FusedMuseSparkRouting.forward_native"}
        sums = {}
        ranks_done = []
        for r in RANKS:
            lo = 32 * r
            ids_needed = [f"L{L}.r{r}.{s}" for s in BIG]
            if time.time() > deadline:
                res["items"].append({"layer": L, "rank": r, "status": "NO TIME"})
                write_json(out / "stage_q3.json", res)
                continue
            if not S.wait(ids_needed, deadline, out, f"q3:L{L}.r{r}"):
                res["items"].append({"layer": L, "rank": r, "status": "NO DATA"})
                write_json(out / "stage_q3.json", res)
                continue
            progress(out, f"gpu:q3:L{L}.r{r}")
            try:
                item = q3_rank(B, M, S, tc, L, r, small, inputs, sums)
            except Exception as exc:  # noqa: BLE001  (recorded: status ERROR = a B1 blocker in the summary)
                item = {"layer": L, "rank": r, "status": "ERROR", "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()[-4000:],
                        "oom": is_oom(exc)}
                for s_ in sums.values():   # this rank's partials may be half-added: no full-layer sum for this layer
                    s_["ranks"] = [-1]
                try:
                    torch.cuda.empty_cache()
                except Exception:  # noqa: BLE001
                    pass
            res["items"].append(item)
            write_json(out / "stage_q3.json", res)
            if item.get("status") == "FAST":
                ranks_done.append(r)
                worst_case = max(item["cases"], key=lambda c: c["vs_marlin"] if finite(c["vs_marlin"]) else math.inf)
                print(f"Q3 L{L} r{r}: {len(item['cases'])} cases {item['seconds']}s | worst vs stock {worst_case['vs_marlin']:.2e} "
                      f"({worst_case['case']}, stock A/A {worst_case['stock_aa']['batch']:.2e}) | M0d nonfinite "
                      f"{sum(c['nonfinite']['m0d'] for c in item['cases'])}", flush=True)
            else:
                print(f"Q3 L{L} r{r}: {item.get('status')} {str(item.get('error') or item.get('prepare_log'))[:200]}", flush=True)
        if len(ranks_done) == len(RANKS) and all(s_["ranks"] == list(RANKS) for s_ in sums.values()):   # the full layer: all 8 EP ranks' partials summed (FP32, one BF16 rounding)
            for (fam, T), s in sums.items():
                res["layer_sums"].append(q3_sum_record(B, L, fam, T, s))
            write_json(out / "stage_q3.json", res)
        del inputs, fr, sums
        torch.cuda.empty_cache()
    return q3_finalize(res)


def q3_finalize(res: dict) -> dict:
    done = [i for i in res["items"] if i.get("status") == "FAST"]
    res["measured_items"] = len(done)
    res["planned_items"] = len(Q1_LAYERS) * len(RANKS)
    res["verdict"] = "COMPLETE" if len(done) == res["planned_items"] else "INCOMPLETE"
    return res


def q3_rank(B, M, S, tc, L: int, r: int, small: dict, inputs: dict, sums: dict) -> dict:
    """One (layer, rank) of Q3: the M0d prepare, stock A / B, every case; adds this rank's outputs to the layer sums."""
    import torch

    lo = 32 * r
    if True:   # (indentation kept from the stage loop this body came from)
            t0 = time.perf_counter()
            tt = rank_tensors(S, L, r, small)
            w = {"w13": tt["gate_up_proj"].to(DEV), "w13_sf": tt["gate_up_proj_weight_scale"].to(DEV),
                 "w13_gs2": tt["gate_up_proj_weight_scale_2"].to(DEV), "w2": tt["down_proj"].to(DEV),
                 "w2_sf": tt["down_proj_weight_scale"].to(DEV), "w2_gs": tt["down_proj_weight_scale_2"].to(DEV)}
            del tt
            norm = real_post_norm(small["post_expert_norm.weight"], float(tc["post_norm_eps"]), L)
            eff_bf16 = norm._get_effective_weight().detach().to(torch.bfloat16)
            layer = B.make_layer(w, lo, norm)
            n0 = len(M._rp_log.lines)
            M._FULL_TEST_PASSED.clear()   # round 2: Q3 admits with the module's later-layer sweep (Q1 owns admission)
            M._FULL_TEST_PASSED.add(define_key(M, layer, w["w13"].device.index))
            M._GIVE_UP.clear()
            fast = M.prepare_layer(layer, group_size=16)
            torch.cuda.synchronize()
            item = {"layer": L, "rank": r, "offset": lo, "prepare_log": M._rp_log.lines[n0:][-2:], "status": "FAST" if fast else "FALLBACK"}
            item["oom"] = is_oom(item["prepare_log"])
            if fast is None:
                del layer, w
                torch.cuda.empty_cache()
                return item
            item["build"] = build_of(fast.defines[0])
            item["defines"] = [list(d) for d in fast.defines]   # round 3: arm identity (the frozen M0d tuples) is validated
            stock_a, stock_b = B.marlin_stock(w, eff_bf16, lo), B.marlin_stock(w, eff_bf16, lo)
            item["cases"] = []
            for (fam, T), (x, ids, tw) in inputs.items():
                y = M._run(fast, x, ids, tw)
                a1, a2, bb = stock_aa_keep(B, stock_a, stock_b, x, ids, tw)
                o = B.oracle(M, layer, fast, x, ids, tw) if (fam == "R" and T in Q3_ORACLE_T) else None
                item["cases"].append(q3_case_record(B, fam, T, y, a1, a2, bb, o, ids, lo))
                s = sums.setdefault((fam, T), {"m0d": 0, "a1": 0, "a2": 0, "b": 0, "oracle": 0 if o is not None else None, "ranks": []})
                for k, v in (("m0d", y), ("a1", a1), ("a2", a2), ("b", bb)) + ((("oracle", o),) if o is not None else ()):
                    s[k] = s[k] + v.float()
                s["ranks"].append(r)
            for t_iso in (32, 128):
                xi, _, _ = inputs[("R", t_iso)]
                _, ids, tw = M._isolation(t_iso, 256, lo, 7000 + t_iso, DEV)
                y = M._run(fast, xi, ids, tw)
                a1, a2, bb = stock_aa_keep(B, stock_a, stock_b, xi, ids, tw)
                o = B.oracle(M, layer, fast, xi, ids, tw)
                item["cases"].append(q3_iso_record(B, t_iso, y, a1, a2, bb, o))
            item["seconds"] = round(time.perf_counter() - t0, 2)
            del fast, layer, w, stock_a, stock_b, norm
            torch.cuda.empty_cache()
            return item


# ---------------------------------------------------------------------------------------------- Q2
def stage_q2(a, out, res):
    import torch
    from sglang.srt.layers.quantization.utils import is_layer_skipped

    B = m0box()
    res["env"] = pins_check(B)
    res["server_flags"] = publish_judge()
    M = fast_module(B)
    tc, q = official_configs()
    torch.set_grad_enabled(False)
    S = Scratch()
    tm = json.loads((MAN / "tensor_map.json").read_text())["tensors"]
    pfx = "model.language_model.layers"
    res["config"] = {k: tc.get(k) for k in ("post_norm_eps", "rms_norm_eps", "num_local_experts", "num_experts_per_tok", "moe_hidden_size",
                                            "moe_intermediate_size", "use_ffn_learnable_scales", "num_hidden_layers")}
    res["config"]["post_norm_eps_equals_kernel"] = float(tc["post_norm_eps"]) == M._POST_NORM_EPS
    res["quant"] = q
    want = {"gate_up_proj": ("U8", [256, 8192, 2048]), "gate_up_proj_weight_scale": ("F8_E4M3", [256, 8192, 256]),
            "gate_up_proj_weight_scale_2": ("F32", [256, 2]), "down_proj": ("U8", [256, 4096, 2048]),
            "down_proj_weight_scale": ("F8_E4M3", [256, 4096, 256]), "down_proj_weight_scale_2": ("F32", [256]),
            "gate_up_proj_input_scale": ("F32", [256, 2]), "down_proj_input_scale": ("F32", [256]), "post_expert_norm.weight": ("BF16", [4096])}
    # shape-only stand-ins for the big natives (never read: _check_shapes looks at dtype / shape / device / contiguity only)
    dummy = {"gate_up_proj": torch.empty((32, 8192, 2048), dtype=torch.uint8, device=DEV),
             "gate_up_proj_weight_scale": torch.empty((32, 8192, 256), dtype=torch.uint8, device=DEV).view(torch.float8_e4m3fn),
             "down_proj": torch.empty((32, 4096, 2048), dtype=torch.uint8, device=DEV),
             "down_proj_weight_scale": torch.empty((32, 4096, 256), dtype=torch.uint8, device=DEV).view(torch.float8_e4m3fn)}
    res["layers"] = []
    res["bf16_layers"] = {}
    for L in (0, 61):
        res["bf16_layers"][L] = {"gate_up_proj": tm.get(f"{pfx}.{L}.mlp.experts.gate_up_proj", {}).get("dtype"),
                                 "has_nvfp4_scale": f"{pfx}.{L}.mlp.experts.gate_up_proj_weight_scale" in tm,
                                 "excluded": [is_layer_skipped(f"{p}.layers.{L}.mlp.experts", q["exclude_modules"]) for p in ("model", "model.language_model")]}
    for L in NVFP4_LAYERS:
        progress(out, f"cpu:q2:L{L}")
        rec = {"layer": L}
        hdr = {}
        for s, (dt, shape) in want.items():
            t = tm.get(f"{pfx}.{L}.mlp.experts.{s}")
            hdr[s] = bool(t and t["dtype"] == dt and t["shape"] == shape)
        rec["header_ok"] = all(hdr.values())
        rec["header"] = hdr
        rec["excluded"] = [is_layer_skipped(f"{p}.layers.{L}.mlp.experts", q["exclude_modules"]) for p in ("model", "model.language_model")]
        if not all(S.ready(f"L{L}.{s}") for s in SMALL):
            rec["status"] = "NO DATA"
            res["layers"].append(rec)
            continue
        small = load_small(S, L)
        norm = real_post_norm(small["post_expert_norm.weight"], float(tc["post_norm_eps"]), L)
        rec["norm"] = norm_facts(M, norm)
        gs13, gs2 = small["gate_up_proj_weight_scale_2"].to(DEV), small["down_proj_weight_scale_2"].to(DEV)
        rec["scale_2"] = scale2_facts(gs13, gs2)
        rec["ranks"] = []
        for r in RANKS:
            lo = 32 * r
            P = torch.nn.Parameter
            mock = torch.nn.Module()
            for n, v in dummy.items():
                mock.register_parameter(n, P(v, requires_grad=False))
            mock.register_parameter("gate_up_proj_weight_scale_2", P(gs13[lo:lo + 32].contiguous(), requires_grad=False))
            mock.register_parameter("down_proj_weight_scale_2", P(gs2[lo:lo + 32].contiguous(), requires_grad=False))
            mock.moe_runner_config = types.SimpleNamespace(is_gated=True)
            mock.expert_tp = False
            mock.num_local_experts, mock.hidden_size, mock.intermediate_size_per_partition, mock.top_k = 32, 4096, 4096, 8
            mock.params_dtype = torch.bfloat16
            mock.local_expert_offset, mock.global_num_experts = lo, 256
            emap = torch.full((256,), -1, dtype=torch.int32)
            emap[lo:lo + 32] = torch.arange(32, dtype=torch.int32)
            mock.register_buffer("_expert_map", emap.to(DEV), persistent=False)
            mock.post_expert_norm = norm
            reason = M._check_layer(mock, 16) or M._check_serving_mode()
            if reason is None and M._kernel_norm_weight(norm) is None:
                reason = "post_expert_norm gain is not exactly 1 + bf16(w')"
            rec["ranks"].append({"rank": r, "refusal": reason})
            del mock
        # scale bytes: the Q1 census where the fetch delivered it, else the sampled 4-expert blocks
        sel = []
        for r in RANKS:
            census = [f"L{L}.r{r}.{s}" for s in ("gate_up_proj_weight_scale", "down_proj_weight_scale")]
            if all(S.ready(i) for i in census):
                tens = [S.load(i, DEV) for i in census]
                sel.append(q2_scale_entry(r, "census (all 32 experts)", 32, byte_stats(*tens), M._scales_prmt_exact(*tens), M._sc6_ok(*tens)))
                del tens
                continue
            blocks, tens = [], []
            for i, it in S.items.items():
                if it["group"] != "q2scales" or it["layer"] != L or it["rank"] != r or not i.endswith(".gate_up_proj_weight_scale"):
                    continue
                pair = [i, i[:-len("gate_up_proj_weight_scale")] + "down_proj_weight_scale"]
                if all(S.ready(j) for j in pair):   # a block counts only with both of its scale tensors
                    blocks.append(tuple(it["rows"]))
                    tens += [S.load(j, DEV) for j in pair]
            blocks.sort()
            if not tens:
                sel.append(q2_scale_entry(r, "none fetched", 0, None, None, None))
                continue
            sel.append(q2_scale_entry(r, "sample", len(blocks) * 4, byte_stats(*tens), M._scales_prmt_exact(*tens), M._sc6_ok(*tens),
                                      [list(b) for b in blocks]))
            del tens
        rec["scale_bytes"] = sel
        res["layers"].append(q2_layer_finalize(rec))
        write_json(out / "stage_q2.json", res)
    res["fetch_state"] = S.fetch_state()
    return q2_stage_finalize(res)


def q2_scale_entry(r: int, source: str, experts: int, stats, prmt, sc6, blocks=None) -> dict:
    """One (layer, rank) scale-byte record (round 3: the only builder; the CPU control calls it)."""
    e = {"rank": int(r), "source": source, "experts": int(experts)}
    if stats is not None:
        e.update(stats)
        e.update(prmt=bool(prmt), sc6=bool(sc6))
    if blocks is not None:
        e["blocks"] = blocks
    return e


def q2_layer_finalize(rec: dict) -> dict:
    sel = rec["scale_bytes"]
    rec["guards_pass_all_ranks"] = all(x["refusal"] is None for x in rec["ranks"])
    rec["sampled_experts"] = sum(x.get("experts", 0) for x in sel)
    rec["any_outside_prmt"] = any(x.get("outside_prmt", 0) > 0 for x in sel)
    rec["any_below_sc6"] = any(x.get("below_0x40", 0) > 0 for x in sel)
    rec["status"] = "MEASURED"
    return rec


def q2_stage_finalize(res: dict) -> dict:
    meas = [x for x in res["layers"] if x.get("status") == "MEASURED"]
    res["measured_layers"] = len(meas)
    res["guard_failures"] = [{"layer": x["layer"], "ranks": [y for y in x["ranks"] if y["refusal"]]} for x in meas if not x["guards_pass_all_ranks"]]
    res["header_failures"] = [x["layer"] for x in res["layers"] if not x["header_ok"] or any(x["excluded"])]
    res["lut_layers"] = [x["layer"] for x in meas if x["any_outside_prmt"]]
    res["prmt_not_sc6_layers"] = [x["layer"] for x in meas if x["any_below_sc6"] and not x["any_outside_prmt"]]
    res["verdict"] = "COMPLETE" if len(meas) == len(NVFP4_LAYERS) else "INCOMPLETE"
    return res


# ---------------------------------------------------------------------------------------------- Q4
def stage_q4(a, out, res):
    import torch

    B = m0box()
    sys.path.insert(0, str(REPO / "h200"))
    import replica_core as rc

    res["env"] = pins_check(B)
    res["server_flags"] = B.publish_config()
    mod = B.load_variant(B.CAND)
    torch.set_grad_enabled(False)
    deadline = time.time() + a.budget_s
    norm = B.make_norm(B.base_weights()["post_norm_w"])
    eff_bf16 = norm._get_effective_weight().detach().to(torch.bfloat16)
    plan = [("board", lo, "default") for lo in B.OFFSETS] + [("board", 0, "swapped"), ("board", 224, "swapped"),
                                                            ("late", 96, "default"), ("late", 96, "swapped"), ("early", 96, "default")]
    uni = {("board", "default"), ("late", "default"), ("late", "swapped")}
    inv, prepares, cases = [], [], []
    res.update(T=list(Q4_T), plan=[list(p) for p in plan], soak_args=Q4_SOAK)
    for kind, lo, config in plan:
        names = [(f"T{t}", "std") for t in Q4_T] + ([(f"uni{t}", "std") for t in Q4_T] if (kind, config) in uni else [])
        inv += [{"config": config, "kind": kind, "lo": lo, "case": n, "class": c, "stock": kind in B.STOCK_KINDS} for n, c in names]
    res["expected_inventory"], res["inventory_scope"] = inv, "q4"
    w_cache = {}
    stock_cache = {}
    oracles, refs = {}, {}
    for kind, lo, config in plan:
        if time.time() > deadline:
            res["stopped"] = "internal deadline"
            break
        progress(out, f"gpu:q4:num:{kind}@{lo}:{config}")
        w = w_cache.setdefault(kind, B.layer_weights(kind))
        block = []
        for t in Q4_T:
            block.append((f"T{t}", *B.serving_input(t, lo, 100 + t), "std"))
            if (kind, config) in uni:
                block.append((f"uni{t}", *B.uniform_input(t, lo, 600 + t), "std"))
        key = (kind, lo)
        sc = stock_cache.setdefault(key, {})
        missing = [c for c in block if c[0] not in sc]
        if missing:   # stock A/A first (as the qualification), once per (weights, offset) block and case
            sa, sb = B.marlin_stock(w, eff_bf16, lo), B.marlin_stock(w, eff_bf16, lo)
            for n, x, ids, tw, ck in missing:
                sc[n] = B.stock_aa(sa, sb, x, ids, tw, ck)
            del sa, sb
        layer = B.make_layer(w, lo, norm)
        fast, rec = B.prepare(mod, B.CAND, layer, config=config, kind=f"{kind}@{lo}")
        prepares.append(rec)
        if fast is None:
            continue
        rows = B.measure(mod, B.CAND, config, kind, lo, fast, layer, block, stock_cache[key], oracles, {}, refs, eff_bf16, None)
        cases += rows
        res["prepares"], res["cases"] = prepares, cases
        write_json(out / "stage_q4.json", res)
        print(f"Q4 numerics {kind}@{lo} {config}: {len(rows)} cases | vs oracle max {B.worst(c['vs_oracle'] for c in rows):.2e} | "
              f"vs stock max {B.worst(c['vs_marlin'] for c in rows):.2e} | bit min {min(c['marlin_bit_equal'] for c in rows):.3f}", flush=True)
        del fast, layer
        torch.cuda.empty_cache()
    res["prepares"], res["cases"] = prepares, cases
    v, why = B.numerics_verdict(res, mod)
    res["numerics_verdict"], res["numerics_why"] = v, why
    del oracles, refs, stock_cache
    torch.cuda.empty_cache()
    write_json(out / "stage_q4.json", res)
    # bit-exact queued vs synced: the qualification's soak_one (bit-exact for M0d, its round-3 bounds), fewer replays
    args = argparse.Namespace(**Q4_SOAK)
    w = w_cache.setdefault("board", B.layer_weights("board"))
    res["soak"] = []
    oc = {}
    for config in ("default", "swapped"):
        layer = B.make_layer(w, 96, norm)
        fast, rec = B.prepare(mod, B.CAND, layer, config=config, kind="board@96")
        res.setdefault("soak_prepares", []).append(rec)
        if fast is None or not rec["path_ok"]:
            res["soak"].append({"config": config, "pass": False, "error": "path gate"})
            continue
        for t in Q4_T:
            if time.time() > deadline:
                res["stopped"] = "internal deadline"
                break
            progress(out, f"gpu:q4:soak:{config}:T{t}")
            t0 = time.perf_counter()
            r = B.soak_one(mod, fast, layer, t, args, rc, oc, config, out)
            r["seconds"] = round(time.perf_counter() - t0, 1)
            res["soak"].append(r)
            write_json(out / "stage_q4.json", res)
            print(f"Q4 soak {config} T{t}: {'PASS' if r['pass'] else 'FAIL'} fail {r['fail']}/{r['N']} synced fail {len(r['synced_fail'])} "
                  f"bits differ synced {r['synced_bits_differ']} queued {r['queued_bits_differ']} {r['seconds']}s", flush=True)
        del fast, layer
        torch.cuda.empty_cache()
    return q4_finalize(res)


def q4_finalize(res: dict) -> dict:
    """Q4's derived stage fields (round 3: one builder, also called by the CPU control)."""
    want = {(c, t) for c in ("default", "swapped") for t in Q4_T}
    got = {(r["config"], r["T"]) for r in res["soak"] if r.get("N", 0) >= Q4_SOAK["replays"]}
    res["soak_complete"] = want <= got
    res["soak_verdict"] = "PASS" if res["soak"] and all(r.get("pass") for r in res["soak"]) else "FAIL"
    full = res["soak_complete"] and len(res["cases"]) == len(res["expected_inventory"])
    res["verdict"] = ("PASS" if res["numerics_verdict"] == "PASS" and res["soak_verdict"] == "PASS" else "FAIL") + ("" if full else " (INCOMPLETE)")
    return res


STAGES = {"q5build": stage_q5build, "q5rank": stage_q5rank, "stockwarm": stage_stockwarm, "q1": stage_q1, "q3": stage_q3,
          "q2": stage_q2, "q4": stage_q4, "q5nonroot": stage_q5nonroot}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=sorted(STAGES))
    ap.add_argument("--out", required=True)
    ap.add_argument("--budget-s", type=float, default=600.0)
    ap.add_argument("--rank", type=int, default=0)
    a = ap.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    if a.stage == "q5rank":   # its JSON is rank_<r>.json, written by the stage itself
        out = Path(a.out)
        res = {"stage": "q5rank", "rank": a.rank}
        try:
            stage_q5rank(a, out, res)
            return 0
        except BaseException as exc:  # noqa: BLE001
            res.update(verdict="CRASH", error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc()[-6000:], t_end=time.time())
            write_json(out / f"rank_{a.rank}.json", res)
            traceback.print_exc()
            return 4
    return stage_main(a.stage, STAGES[a.stage], a)


if __name__ == "__main__":
    sys.exit(main())
