"""Opt-in, report-only numerics capture for the 8-GPU diagnostic arms (T3 round 7 item 6; full_depth_8gpu.sh
--numerics-capture). Active only when M0_NUMERICS_CAPTURE=<dir> is set (sitecustomize.py next to this file calls
install()); otherwise nothing is patched and nothing is written. On import of the SGLang modules it patches, in every
server process:
  models.muse_spark.MuseSpark1xMoE.__init__: tags its experts module with (layer_idx, prefix);
  quantization.muse_spark_nvfp4_moe ..._process_weights_for_marlin: before the original (which repacks or frees them)
    records the layer's EP offset, the shapes and raw-byte checksums (refmath.tensor_checksum) of the six
    checkpoint-layout expert tensors and the two global-scale tensors; with M0_CAPTURE_WEIGHT_LAYERS also the full
    local tensors of those layers (own byte bound);
  layers.muse_spark_fp4_moe.MuseSpark1xFp4Experts._forward_marlin: applies pre_expert_norm itself (the original's first
    step) and calls the original without it. On eager calls only (never while a CUDA graph is captured) it records
    the post-norm row-RMS histogram of every call (up to M0_CAPTURE_SUMMARY_CALLS per layer), both norms once per
    layer, and for up to M0_CAPTURE_CALLS calls per selected layer up to M0_CAPTURE_ROWS rows (half evenly spaced,
    half the smallest row RMS): post-norm x, topk ids, topk weights and the local weighted-sum output.
Every write is charged to a per-process byte bound (M0_CAPTURE_MAX_BYTES); a write that would pass it is skipped and
counted. A hook error is counted and logged once; it never reaches serving.
"""
from __future__ import annotations

import importlib.abc
import importlib.machinery
import io
import json
import os
import sys
import threading
import time

ENV = "M0_NUMERICS_CAPTURE"
HIST_LO, HIST_STEP, HIST_N = -40.0, 0.25, 200          # log2(row RMS) bins over [2^-40, 2^10)
EXPERT_TENSORS = ("gate_up_proj", "gate_up_proj_weight_scale", "gate_up_proj_weight_scale_2", "down_proj",
                  "down_proj_weight_scale", "down_proj_weight_scale_2")
TARGETS = {"sglang.srt.models.muse_spark": "model", "sglang.srt.layers.muse_spark_fp4_moe": "fp4",
           "sglang.srt.layers.quantization.muse_spark_nvfp4_moe": "quant"}


def config_from_env(env=None) -> dict:
    env = os.environ if env is None else env
    return {"root": env.get(ENV, ""), "layers": env.get("M0_CAPTURE_LAYERS", "all"),
            "rows": int(env.get("M0_CAPTURE_ROWS", "64")), "calls": int(env.get("M0_CAPTURE_CALLS", "4")),
            "summary_calls": int(env.get("M0_CAPTURE_SUMMARY_CALLS", "2000")),
            "max_bytes": int(env.get("M0_CAPTURE_MAX_BYTES", str(1 << 30))),
            "weight_layers": env.get("M0_CAPTURE_WEIGHT_LAYERS", ""),
            "max_weight_bytes": int(env.get("M0_CAPTURE_MAX_WEIGHT_BYTES", str(8 << 30)))}


def select_rows(rms, n: int) -> list:
    """Deterministic sample of at most n row indices: half evenly spaced, the rest the smallest row RMS."""
    t = int(rms.numel())
    if t <= n:
        return list(range(t))
    even = sorted({int(round(k * (t - 1) / max(1, n // 2 - 1))) for k in range(n // 2)})
    small = [int(i) for i in rms.argsort()[: n].tolist() if int(i) not in even][: n - len(even)]
    return sorted(set(even) | set(small))


def rms_histogram(rms) -> dict:
    """Sparse log2 histogram of row RMS values (exact at the 2^k edges), plus the zero count and min / max."""
    import torch

    v = rms.float()
    zero = int((v <= 0).sum())
    pos = v[v > 0]
    out = {"n": int(v.numel()), "zero": zero, "min": float(v.min()) if v.numel() else None, "max": float(v.max()) if v.numel() else None}
    if pos.numel():
        idx = ((torch.log2(pos) - HIST_LO) / HIST_STEP).floor().clamp(0, HIST_N - 1).long()
        cnt = torch.bincount(idx, minlength=HIST_N).tolist()
        out["hist"] = {str(i): c for i, c in enumerate(cnt) if c}
    else:
        out["hist"] = {}
    return out


def _quantiles(t) -> dict:
    v = t.detach().float().reshape(-1).sort().values
    if not v.numel():
        return {}
    q = lambda p: float(v[min(v.numel() - 1, int(round(p * (v.numel() - 1))))])  # noqa: E731
    return {"min": float(v[0]), "p0.001": q(0.001), "p0.5": q(0.5), "p0.99": q(0.99), "max": float(v[-1])}


class Recorder:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.lock = threading.Lock()
        self.bytes = self.wbytes = self.skipped = self.errors = 0
        self.calls, self.samples, self.normed, self.dir = {}, {}, set(), None
        self.layer_owner = {}   # layer_idx -> tags issued in this process (a draft model reusing indices gets 1000 * n + idx)
        self.layer_sel = None if cfg["layers"] == "all" else {int(x) for x in cfg["layers"].split(",") if x}
        self.weight_sel = {int(x) for x in cfg["weight_layers"].split(",") if x}

    # ---------------------------------------------------------------- files
    def _rank(self):
        try:
            import torch.distributed as dist
            if dist.is_available() and dist.is_initialized():
                return dist.get_rank()
        except Exception:  # noqa: BLE001 - report only
            pass
        return None

    def _dir(self) -> str:
        if self.dir is None:
            rank = self._rank()
            d = os.path.join(self.cfg["root"], f"rank{rank if rank is not None else 'X'}_pid{os.getpid()}")
            os.makedirs(d, exist_ok=True)
            self.dir = d
            self._bounded(d, "meta.json", json.dumps({"pid": os.getpid(), "rank": rank, "cfg": self.cfg,
                                                      "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}).encode())
        return self.dir

    def _bounded(self, d: str, name: str, data: bytes, *, weights: bool = False) -> bool:
        """The only writer: charges every byte to its bound first; a write that would pass the bound is skipped."""
        with self.lock:
            used, limit = (self.wbytes, self.cfg["max_weight_bytes"]) if weights else (self.bytes, self.cfg["max_bytes"])
            if used + len(data) > limit:
                self.skipped += 1
                return False
            with open(os.path.join(d, name), "ab" if name.endswith(".jsonl") else "wb") as fh:
                fh.write(data)
            if weights:
                self.wbytes += len(data)
            else:
                self.bytes += len(data)
            return True

    def _write(self, name: str, data: bytes, *, weights: bool = False) -> bool:
        return self._bounded(self._dir(), name, data, weights=weights)

    def _line(self, name: str, rec: dict) -> bool:
        return self._write(name, (json.dumps(rec) + "\n").encode())

    def _pt(self, name: str, obj, *, weights: bool = False) -> bool:
        import torch

        buf = io.BytesIO()
        torch.save(obj, buf)
        return self._write(name, buf.getvalue(), weights=weights)

    def error(self, where: str, exc: BaseException) -> None:
        self.errors += 1
        if self.errors <= 3:
            sys.stderr.write(f"[m0-capture] {where}: {type(exc).__name__}: {exc} (report-only hook; serving continues)\n")
            try:
                self._line("errors.jsonl", {"where": where, "error": f"{type(exc).__name__}: {exc}"})
            except Exception:  # noqa: BLE001
                pass

    # ---------------------------------------------------------------- weights (load time)
    def on_weights(self, layer) -> None:
        import torch

        from refmath import tensor_checksum

        li, prefix = getattr(layer, "_m0_capture_layer", -1), getattr(layer, "_m0_capture_prefix", None)
        rec = {"L": li, "prefix": prefix, "offset": int(getattr(layer, "local_expert_offset", -1)),
               "n_local": int(getattr(layer, "num_local_experts", -1)), "fast_env": os.environ.get("SGLANG_ENABLE_MUSE_SPARK_FAST_MOE"),
               "global_experts": int(getattr(layer, "global_num_experts", -1)), "hidden": int(getattr(layer, "hidden_size", -1)),
               "tensors": {}}
        tensors = {}
        for name in EXPERT_TENSORS:
            t = getattr(layer, name, None)
            if isinstance(t, torch.Tensor):
                tensors[name] = t
                rec["tensors"][name] = {"shape": list(t.shape), "dtype": str(t.dtype), "checksum": tensor_checksum(t)}
        self._line("weights.jsonl", rec)
        small = {k: tensors[k].detach().float().cpu() for k in ("gate_up_proj_weight_scale_2", "down_proj_weight_scale_2") if k in tensors}
        self._pt(f"gscale_L{li:02d}.pt", {"L": li, "offset": rec["offset"], **small})
        if li in self.weight_sel:
            full = {k: v.detach().contiguous().view(torch.uint8).cpu() if v.element_size() == 1 else v.detach().cpu()
                    for k, v in tensors.items()}
            self._pt(f"weights_L{li:02d}.pt", {"L": li, "offset": rec["offset"], "dtypes": {k: str(v.dtype) for k, v in tensors.items()},
                                               **full}, weights=True)

    # ---------------------------------------------------------------- forward (eager calls)
    def _norms(self, li: int, post_norm, pre_norm) -> None:
        import torch

        rec = {"L": li}
        if pre_norm is not None:
            g = pre_norm._get_effective_weight() if hasattr(pre_norm, "_get_effective_weight") else None
            rec["pre"] = {"class": type(pre_norm).__name__, "eps": float(getattr(pre_norm, "eps", float("nan"))),
                          "gain_abs": _quantiles(g.abs()) if isinstance(g, torch.Tensor) else None,
                          "gain_rms": float(g.float().pow(2).mean().sqrt()) if isinstance(g, torch.Tensor) else None}
        if post_norm is not None:
            eff = post_norm._get_effective_weight()
            w = getattr(post_norm, "weight", None)
            rec["post"] = {"class": type(post_norm).__name__, "eps": float(getattr(post_norm, "eps", float("nan"))),
                           "gain_center": float(getattr(post_norm, "gain_center", float("nan")))}
            self._pt(f"postnorm_L{li:02d}.pt", {"L": li, "eff_bf16": eff.detach().to(torch.bfloat16).cpu(),
                                                "weight": None if w is None else w.detach().cpu(), **rec["post"]})
        self._line("norms.jsonl", rec)

    def on_forward(self, experts, x, ids, tw, out, post_norm, pre_norm) -> None:
        import torch

        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            return
        li = getattr(experts, "_m0_capture_layer", -1)
        n_call = self.calls.get(li, 0)
        self.calls[li] = n_call + 1
        fast = getattr(experts, "fast_moe", None) is not None
        rms = x.detach().float().pow(2).mean(-1).sqrt()
        if li not in self.normed:
            self.normed.add(li)
            self._norms(li, post_norm, pre_norm)
        if n_call < self.cfg["summary_calls"]:
            self._line("summary.jsonl", {"L": li, "call": n_call, "fast": fast, **rms_histogram(rms)})
        if (self.layer_sel is not None and li not in self.layer_sel) or self.samples.get(li, 0) >= self.cfg["calls"]:
            return
        rows = select_rows(rms, self.cfg["rows"])
        idx = torch.tensor(rows, device=x.device, dtype=torch.long)
        sample = {"L": li, "prefix": getattr(experts, "_m0_capture_prefix", None), "call": n_call, "T": int(x.shape[0]),
                  "offset": int(getattr(experts, "local_expert_offset", -1)), "n_local": int(getattr(experts, "num_local_experts", -1)),
                  "fast": fast, "rows": rows, "x": x.detach()[idx].to(torch.bfloat16).cpu(),
                  "ids": ids.detach()[idx].to(torch.int32).cpu(), "tw": tw.detach()[idx].to(torch.float32).cpu(),
                  "out": out.detach()[idx].to(torch.bfloat16).cpu()}
        if self._pt(f"sample_L{li:02d}_c{n_call:05d}.pt", sample):
            self.samples[li] = self.samples.get(li, 0) + 1


# -------------------------------------------------------------------- patches
def _patch_model(module, rec: Recorder) -> None:
    cls = module.MuseSpark1xMoE
    orig = cls.__init__

    def __init__(self, *args, **kwargs):
        orig(self, *args, **kwargs)
        try:
            names = orig.__code__.co_varnames[1:orig.__code__.co_argcount]
            bound = dict(zip(names, args), **kwargs)
            experts = self._modules.get("experts")
            if experts is not None:
                idx = int(bound.get("layer_idx", -1))
                n = rec.layer_owner.get(idx, 0)
                rec.layer_owner[idx] = n + 1
                object.__setattr__(experts, "_m0_capture_layer", idx + 1000 * n)   # n > 0: another model's layer
                object.__setattr__(experts, "_m0_capture_prefix", bound.get("prefix"))
        except Exception as exc:  # noqa: BLE001
            rec.error("tag layer", exc)
    cls.__init__ = __init__


def _patch_fp4(module, rec: Recorder) -> None:
    cls = module.MuseSpark1xFp4Experts
    orig = cls._forward_marlin

    def _forward_marlin(self, hidden_states, topk_scores, topk_ids, post_expert_norm, pre_expert_norm=None):
        if pre_expert_norm is not None:
            hidden_states = pre_expert_norm(hidden_states)
        out = orig(self, hidden_states, topk_scores, topk_ids, post_expert_norm, pre_expert_norm=None)
        try:
            rec.on_forward(self, hidden_states, topk_ids, topk_scores, out, post_expert_norm, pre_expert_norm)
        except Exception as exc:  # noqa: BLE001
            rec.error("forward capture", exc)
        return out
    cls._forward_marlin = _forward_marlin


def _patch_quant(module, rec: Recorder) -> None:
    patched = 0
    for obj in list(vars(module).values()):
        if isinstance(obj, type) and "_process_weights_for_marlin" in vars(obj):
            orig = vars(obj)["_process_weights_for_marlin"]

            def _process_weights_for_marlin(self, layer, _orig=orig):
                try:
                    rec.on_weights(layer)
                except Exception as exc:  # noqa: BLE001
                    rec.error("weights capture", exc)
                return _orig(self, layer)
            obj._process_weights_for_marlin = _process_weights_for_marlin
            patched += 1
    if not patched:
        rec.error("quant patch", RuntimeError("no class with _process_weights_for_marlin"))


PATCHES = {"model": _patch_model, "fp4": _patch_fp4, "quant": _patch_quant}


class _Loader(importlib.abc.Loader):
    def __init__(self, inner, after):
        self.inner, self.after = inner, after

    def create_module(self, spec):
        return self.inner.create_module(spec)

    def exec_module(self, module):
        self.inner.exec_module(module)
        self.after(module)

    def __getattr__(self, name):  # get_source / get_filename / is_package ... stay the real loader's
        return getattr(self.inner, name)


class _Finder(importlib.abc.MetaPathFinder):
    def __init__(self, rec: Recorder):
        self.rec = rec

    def find_spec(self, name, path, target=None):
        kind = TARGETS.get(name)
        if kind is None:
            return None
        spec = importlib.machinery.PathFinder.find_spec(name, path)
        if spec is None or spec.loader is None:
            return None

        def after(module, kind=kind):
            try:
                PATCHES[kind](module, self.rec)
            except Exception as exc:  # noqa: BLE001
                self.rec.error(f"patch {kind}", exc)
        spec.loader = _Loader(spec.loader, after)
        return spec


def install(env=None):
    """Patch on import (report only). Returns the Recorder, or None when M0_NUMERICS_CAPTURE is unset."""
    cfg = config_from_env(env)
    if not cfg["root"]:
        return None
    rec = Recorder(cfg)
    sys.meta_path.insert(0, _Finder(rec))
    return rec


__all__ = ["install", "Recorder", "config_from_env", "select_rows", "rms_histogram", "HIST_LO", "HIST_STEP", "HIST_N"]
