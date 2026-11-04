#!/usr/bin/env python3
"""CPU fixtures for the 8-GPU helper's report-only numerics capture (T3 round 7 item 6; box/numerics_capture/).
CUDA hidden, synthetic tensors, no server, no GPU:

  CUDA_VISIBLE_DEVICES= .venv/bin/python -I serving/m0_20261103/tests/numerics_capture_fixtures.py

 1. refmath's own BF16 rounding and E4M3 decode equal torch's conversions (all 256 E4M3 codes; 2e6 FP32 / FP64
    values across the normal and subnormal range).
 2. stock_first at its boundaries: the 2^-7 edge, the 2^-14 grid, ties to even.
 3. a synthetic layer with known accumulators: analyze.run_models reproduces the exact gate/up share below 2^-7 (0.25
    by construction), the down share and the O / Os outputs of an independent per-row recomputation, and paired()
    reports the exact bit counts and recovery.
 4. the full pipeline: a capture written by the real Recorder plus a fake safetensors checkpoint -> analyze.main ->
    the layer verified by checksum, the known shares, recovery 1.0; one corrupted checkpoint byte -> 'unverified'.
 5. with M0_NUMERICS_CAPTURE unset the hook imports nothing, patches nothing and writes nothing (a positive control
    with it set installs the finder).
 6. the byte bound: total bytes on disk never pass M0_CAPTURE_MAX_BYTES, and the skipped writes are counted.
 7. the patches on fake sglang modules: layer tagging (a second model's reused index is tagged 1000 + idx), the weights
    record, the forward wrapper returns the original output bit for bit with the pre-norm applied once, and nothing
    is recorded while a CUDA graph is captured.
 8. launcher / client: bash -n; the launcher refuses an absent image, a bad --variant and a bad --capture-env before
    any work; `layers --variant m0c` counts m0c lines and the default (m0b) does not.
"""
from __future__ import annotations

import importlib.util
import json
import math
import os
import struct
import subprocess
import sys
import tempfile
import types
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
M0 = HERE.parent
CAP = M0 / "box/numerics_capture"
sys.path.insert(0, str(CAP))
import analyze as A  # noqa: E402
import capture_hook as H  # noqa: E402
import refmath as R  # noqa: E402

RESULTS = []


def check(name, cond, detail=""):
    RESULTS.append((name, bool(cond)))
    print(f"{'OK ' if cond else 'BAD'} {name} {detail}", flush=True)


# ---------------------------------------------------------------------------------------------- 1, 2
def fixture_rounding():
    g = torch.Generator().manual_seed(1)
    e = torch.empty(1_000_000, dtype=torch.float64).uniform_(-140, 40, generator=g)
    sgn = torch.where(torch.rand(1_000_000, generator=g) < 0.5, -1.0, 1.0).double()
    x64 = 2.0 ** e * sgn * (1 + torch.rand(1_000_000, generator=g, dtype=torch.float64))
    ref = x64.to(torch.float32).to(torch.bfloat16).to(torch.float64)
    check("refmath.bf16_round == torch FP64 -> FP32 -> BF16 on 1e6 values (2^-140 .. 2^40, subnormals included)",
          bool(torch.equal(R.bf16_round(x64), ref)))
    x32 = x64.to(torch.float32)
    check("refmath.bf16_round == torch FP32 -> BF16 on 1e6 FP32 values", bool(torch.equal(R.bf16_round(x32), x32.to(torch.bfloat16).double())))
    codes = torch.arange(256, dtype=torch.uint8)
    mine = R.e4m3_decode(codes)
    theirs = codes.view(torch.float8_e4m3fn).to(torch.float64)
    finite = ~torch.isnan(theirs)
    check("refmath.e4m3_decode == torch float8_e4m3fn for all 254 finite codes (NaN codes NaN)",
          bool(torch.equal(mine[finite], theirs[finite])) and bool(torch.isnan(mine[~finite]).all()) and int((~finite).sum()) == 2)
    q = R.SUB_Q
    acc = torch.tensor([1.125 * q, 1.5 * q, 2.5 * q, -1.5 * q, 0.5 * q, 2.0 ** -7, 2.0 ** -7 * (1 - 2 ** -20), 0.0, 1e-30],
                       dtype=torch.float64)
    want = torch.tensor([q, 2 * q, 2 * q, -2 * q, 0.0, 2.0 ** -7, 2.0 ** -7, 0.0, 0.0], dtype=torch.float64)
    got = R.stock_first(acc)
    check("stock_first: 2^-14 grid below 2^-7, ties to even (1.5 -> 2, 2.5 -> 2, 0.5 -> 0), the 2^-7 edge, normal above",
          bool(torch.equal(got, want)), f"(got {got.tolist()})")


# ---------------------------------------------------------------------------------------------- 3: synthetic layer
H_, I_, E_LOC, OFF = 32, 16, 4, 32
CODE_ONE = 2                                    # E2M1 +1.0
SC = {"1.125*2^-6": 0x09, "4": 0x48, "1": 0x38, "2^-9": 0x01, "448": 0x7E}


def synthetic_weights(seed=3) -> dict:
    """Experts with known gate/up accumulators for x = one-hot(feature 0) * 2^-8: rows 0-7 (gate) scale 1.125 * 2^-6
    -> acc 1.125 * 2^-14 (stock-subnormal, off the 2^-14 grid); rows 8-31 scale 4 -> acc 2^-6 (normal). Down rows use
    one input feature each with mixed scales."""
    g = torch.Generator().manual_seed(seed)
    w13 = torch.zeros((E_LOC, 2 * I_, H_ // 2), dtype=torch.uint8)
    w13[:, :, 0] = CODE_ONE
    s13 = torch.full((E_LOC, 2 * I_, H_ // 16), SC["1"], dtype=torch.uint8)
    s13[:, :8, 0] = SC["1.125*2^-6"]
    s13[:, 8:, 0] = SC["4"]
    w2 = torch.zeros((E_LOC, H_, I_ // 2), dtype=torch.uint8)
    for n in range(H_):
        j = n % I_
        w2[:, n, j // 2] = CODE_ONE << (4 * (j % 2))
    s2 = torch.randint(0x30, 0x7E, (E_LOC, H_, I_ // 16), generator=g, dtype=torch.uint8)
    gs13 = torch.ones((E_LOC, 2), dtype=torch.float32)
    gs2 = torch.ones((E_LOC,), dtype=torch.float32) * 64.0
    return {"gate_up_proj": w13, "gate_up_proj_weight_scale": s13.view(torch.float8_e4m3fn), "gate_up_proj_weight_scale_2": gs13,
            "down_proj": w2, "down_proj_weight_scale": s2.view(torch.float8_e4m3fn), "down_proj_weight_scale_2": gs2}


def synthetic_inputs(t=6, seed=4):
    g = torch.Generator().manual_seed(seed)
    x = torch.zeros((t, H_), dtype=torch.bfloat16)
    x[:, 0] = 2.0 ** -8
    ids = torch.stack([torch.randperm(64, generator=g)[:3] for _ in range(t)]).to(torch.int32)
    ids[:, 0] = OFF + torch.arange(t) % E_LOC          # every row has at least one local route
    tw = torch.rand((t, 3), generator=g)
    return x, ids, tw / tw.sum(-1, keepdim=True)


def per_row_reference(x, ids, tw, w, eff, eps, mode):
    """Independent orchestration: one row and one slot at a time (refmath primitives only)."""
    gs13, gs2 = R.stock_global_scales(w["gate_up_proj_weight_scale_2"], w["down_proj_weight_scale_2"])
    out = torch.zeros((x.shape[0], H_), dtype=torch.float64)
    sub1 = sub2 = n1 = n2 = 0
    for r in range(x.shape[0]):
        for k in range(ids.shape[1]):
            le = int(ids[r, k]) - OFF
            if not 0 <= le < E_LOC:
                continue
            w13 = R.dequant(w["gate_up_proj"][le], w["gate_up_proj_weight_scale"][le])
            w2 = R.dequant(w["down_proj"][le], w["down_proj_weight_scale"][le])
            z, a1, a2 = R.expert_forward(x[r:r + 1].double(), w13, w2, float(gs13[le]), float(gs2[le]), eff.double(), eps, mode)
            out[r] += z[0] * float(tw[r, k])
            sub1 += int((a1.abs() < R.SUB_ACC).sum())
            n1 += a1.numel()
            sub2 += int((a2.abs() < R.SUB_ACC).sum())
            n2 += a2.numel()
    return R.bf16_round(out).to(torch.bfloat16), sub1, n1, sub2, n2


def fixture_synthetic_layer():
    w = synthetic_weights()
    x, ids, tw = synthetic_inputs()
    eff = (1 + 0.05 * torch.randn(H_, generator=torch.Generator().manual_seed(5))).to(torch.bfloat16)
    eps = 1e-8
    gs13, gs2 = R.stock_global_scales(w["gate_up_proj_weight_scale_2"], w["down_proj_weight_scale_2"])
    stats = A.AccStats()
    models = A.run_models([{"x": x, "ids": ids, "tw": tw}], w, gs13, gs2, eff, eps, OFF, E_LOC, "cpu", stats)
    o, os_ = models[0]
    o_ref, s1, n1, s2, n2 = per_row_reference(x, ids, tw, w, eff, eps, "exact")
    os_ref = per_row_reference(x, ids, tw, w, eff, eps, "stock")[0]
    rep = stats.report()
    check("synthetic layer: gate/up accumulators below 2^-7 = 0.25 exactly (rows 0-7 of 32 by construction)",
          rep["gemm1"]["share_below_2^-7"] == 0.25 and s1 / n1 == 0.25, f"({rep['gemm1']})")
    check("synthetic layer: down share equals the independent per-row count", rep["gemm2"]["share_below_2^-7"] == s2 / n2,
          f"({rep['gemm2']['share_below_2^-7']} vs {s2 / n2})")
    check("synthetic layer: O and Os equal the independent per-row recomputation bit for bit",
          bool(torch.equal(o.view(torch.int16), o_ref.view(torch.int16))) and bool(torch.equal(os_.view(torch.int16), os_ref.view(torch.int16))))
    n_diff = int((o.view(torch.int16) != os_.view(torch.int16)).sum())
    p_stock = A.paired(os_, o, os_)    # an "arm" that IS the stock-scale model
    p_exact = A.paired(o, o, os_)      # an "arm" that IS the exact model
    check(f"synthetic layer: O and Os differ on {n_diff} of {o.numel()} outputs (the off-grid gate rows reach the output)",
          n_diff > 0)
    check("paired(): stock-scale arm -> bit vs Os 1.0, O != out on exactly those outputs, recovery 1.0; exact arm -> bit vs O 1.0, "
          "recovery None", p_stock["bit_vs_Os"] == 1.0 and p_stock["O_ne_out"] == n_diff and p_stock["recovery"] == 1.0
          and p_exact["bit_vs_O"] == 1.0 and p_exact["O_ne_out"] == 0 and p_exact["recovery"] is None)
    return w, x, ids, tw, eff, eps, os_


# ---------------------------------------------------------------------------------------------- 4: full pipeline
ST_CODES = {torch.uint8: "U8", torch.float8_e4m3fn: "F8_E4M3", torch.float32: "F32", torch.bfloat16: "BF16"}


def write_safetensors(path: Path, tensors: dict) -> None:
    header, blobs, off = {}, [], 0
    for k, t in tensors.items():
        b = t.contiguous().view(torch.uint8).reshape(-1).numpy().tobytes()
        header[k] = {"dtype": ST_CODES[t.dtype], "shape": list(t.shape), "data_offsets": [off, off + len(b)]}
        blobs.append(b)
        off += len(b)
    h = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(h)) + h + b"".join(blobs))


class FakeNorm:
    def __init__(self, eff):
        self.eff, self.weight, self.eps, self.gain_center = eff, eff.float() - 1.0, 1e-8, 1.0

    def _get_effective_weight(self):
        return self.eff


def fake_global_checkpoint(w: dict, L: int, root: Path) -> dict:
    """64 global experts whose slice [32, 36) is w; other experts random."""
    g = torch.Generator().manual_seed(9)
    full = {}
    for k, t in w.items():
        shape = (64, *t.shape[1:])
        if t.dtype == torch.float32:
            big = torch.rand(shape, generator=g, dtype=torch.float32)
            big[OFF:OFF + E_LOC] = t
        else:  # 1-byte tensors: build on uint8 views (float8 slice assignment is not needed)
            big = torch.randint(0, 255, shape, generator=g, dtype=torch.uint8)
            big[OFF:OFF + E_LOC] = t.contiguous().view(torch.uint8)
            big = big.view(t.dtype)
        full[f"model.layers.{L}.mlp.experts.{k}"] = big
    write_safetensors(root / "model-00001.safetensors", full)
    (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {k: "model-00001.safetensors" for k in full}}))
    return full


def fixture_pipeline(w, x, ids, tw, eff, eps, os_):
    tmp = Path(tempfile.mkdtemp(prefix="m0cap_fix_"))
    cap, ckpt = tmp / "capture", tmp / "ckpt"
    ckpt.mkdir()
    L = 5
    fake_global_checkpoint(w, L, ckpt)
    rec = H.Recorder(H.config_from_env({H.ENV: str(cap)}))
    layer = types.SimpleNamespace(**w, _m0_capture_layer=L, _m0_capture_prefix="model.layers.5.mlp", local_expert_offset=OFF,
                                  num_local_experts=E_LOC, fast_moe=None)
    rec.on_weights(layer)
    rec.on_forward(layer, x, ids, tw, os_, FakeNorm(eff), None)   # the arm's output IS the stock-scale model
    out_json = tmp / "report.json"
    rc = A.main(["--arm", f"stock={cap}", "--ckpt", str(ckpt), "--device", "cpu", "--out", str(out_json)])
    rep = json.loads(out_json.read_text())
    lay = next(iter(rep["arms"]["stock"]["layers"].values()))
    check("pipeline: analyze.main exit 0 and the layer verified by the server-recorded checksums",
          rc == 0 and lay.get("verified") is True, f"({lay.get('reason')})")
    check("pipeline: gate/up share 0.25 and recovery 1.0 from the capture files",
          lay.get("mechanism", {}).get("gemm1", {}).get("share_below_2^-7") == 0.25 and lay["paired"]["recovery"] == 1.0
          and lay["paired"]["bit_vs_Os"] == 1.0)
    check("pipeline: coverage lists the missing NVFP4 layers and EP offsets (report only)",
          any("no weight record" in p for p in rep["problems"]) and any("EP offsets" in p for p in rep["problems"]))
    # one corrupted byte inside the rank's slice of the checkpoint: the mapping check must refuse the layer
    path = ckpt / "model-00001.safetensors"
    data = bytearray(path.read_bytes())
    n = int.from_bytes(data[:8], "little")
    hdr = json.loads(data[8:8 + n])
    info = hdr[f"model.layers.{L}.mlp.experts.down_proj"]
    row = math.prod(info["shape"][1:])
    pos = 8 + n + info["data_offsets"][0] + OFF * row + 3
    data[pos] ^= 0x11
    path.write_bytes(bytes(data))
    A.main(["--arm", f"stock={cap}", "--ckpt", str(ckpt), "--device", "cpu", "--out", str(out_json)])
    lay = next(iter(json.loads(out_json.read_text())["arms"]["stock"]["layers"].values()))
    check("pipeline: one corrupted checkpoint byte in the rank's slice -> layer 'unverified' (no statistics)",
          lay.get("verified") is False and "checksum" in str(lay.get("reason")) and "mechanism" not in lay, f"({lay.get('reason')})")


# ---------------------------------------------------------------------------------------------- 5, 6
def fixture_env_unset():
    tmp = Path(tempfile.mkdtemp(prefix="m0cap_env_"))
    probe = ("import sys, os\nprint(int('capture_hook' in sys.modules), "
             "sum(type(f).__module__ == 'capture_hook' for f in sys.meta_path), sorted(os.listdir('.')))\n")
    env = {k: v for k, v in os.environ.items() if k != H.ENV}
    env.update(PYTHONPATH=str(CAP), CUDA_VISIBLE_DEVICES="")
    r = subprocess.run([sys.executable, "-c", probe], cwd=tmp, env=env, capture_output=True, text=True, timeout=120)
    check("hook with M0_NUMERICS_CAPTURE unset: sitecustomize imports no capture_hook, installs no finder, writes nothing",
          r.returncode == 0 and r.stdout.strip() == "0 0 []", f"(stdout {r.stdout.strip()!r} {r.stderr.strip()[-200:]})")
    env[H.ENV] = str(tmp / "cap")
    r = subprocess.run([sys.executable, "-c", probe], cwd=tmp, env=env, capture_output=True, text=True, timeout=120)
    check("positive control: with it set, sitecustomize installs capture_hook's finder (still no file before a capture)",
          r.returncode == 0 and r.stdout.strip() == "1 1 []", f"(stdout {r.stdout.strip()!r})")
    check("install() with the variable unset returns None", H.install({}) is None)


def fixture_byte_bound():
    tmp = Path(tempfile.mkdtemp(prefix="m0cap_bound_"))
    limit = 20_000
    rec = H.Recorder(H.config_from_env({H.ENV: str(tmp), "M0_CAPTURE_MAX_BYTES": str(limit), "M0_CAPTURE_CALLS": "1000"}))
    layer = types.SimpleNamespace(_m0_capture_layer=3, local_expert_offset=0, num_local_experts=4, fast_moe=None)
    g = torch.Generator().manual_seed(2)
    for _ in range(60):
        x = torch.randn((16, 32), generator=g).to(torch.bfloat16)
        rec.on_forward(layer, x, torch.zeros((16, 8), dtype=torch.int32), torch.ones((16, 8)), x, FakeNorm(torch.ones(32, dtype=torch.bfloat16)), None)
    total = sum(f.stat().st_size for f in tmp.rglob("*") if f.is_file())
    check(f"byte bound: {total} B on disk <= M0_CAPTURE_MAX_BYTES {limit}, {rec.skipped} writes skipped and counted",
          0 < total <= limit and rec.skipped > 0 and total == rec.bytes)


# ---------------------------------------------------------------------------------------------- 7: patches
FAKE = {
    "sglang/__init__.py": "", "sglang/srt/__init__.py": "", "sglang/srt/layers/__init__.py": "",
    "sglang/srt/layers/quantization/__init__.py": "", "sglang/srt/models/__init__.py": "",
    "sglang/srt/layers/muse_spark_fp4_moe.py": (
        "import torch\n"
        "class MuseSpark1xFp4Experts(torch.nn.Module):\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        self.local_expert_offset, self.num_local_experts, self.fast_moe, self.calls = 64, 4, None, []\n"
        "        g = torch.Generator().manual_seed(0)\n"
        "        self.gate_up_proj = torch.nn.Parameter(torch.randint(0, 255, (4, 32, 16), generator=g, dtype=torch.uint8), requires_grad=False)\n"
        "        self.down_proj_weight_scale_2 = torch.nn.Parameter(torch.ones(4), requires_grad=False)\n"
        "    def _forward_marlin(self, hidden_states, topk_scores, topk_ids, post_expert_norm, pre_expert_norm=None):\n"
        "        self.calls.append(pre_expert_norm is None)\n"
        "        if pre_expert_norm is not None:\n"
        "            hidden_states = pre_expert_norm(hidden_states)\n"
        "        return (hidden_states.float() * 3 + topk_scores.sum()).to(torch.bfloat16)\n"),
    "sglang/srt/layers/quantization/muse_spark_nvfp4_moe.py": (
        "class MuseSparkNvFp4FusedMoEMethod:\n"
        "    def _process_weights_for_marlin(self, layer):\n"
        "        layer.processed = True\n"
        "        return 'orig'\n"),
    "sglang/srt/models/muse_spark.py": (
        "import torch\n"
        "from sglang.srt.layers.muse_spark_fp4_moe import MuseSpark1xFp4Experts\n"
        "class MuseSpark1xMoE(torch.nn.Module):\n"
        "    def __init__(self, config, layer_idx, nvfp4_checkpoint, prefix, quant_config=None):\n"
        "        super().__init__()\n"
        "        self.experts = MuseSpark1xFp4Experts()\n"),
}
PATCH_PROBE = r'''
import json, os, torch
from sglang.srt.models.muse_spark import MuseSpark1xMoE
from sglang.srt.layers.quantization.muse_spark_nvfp4_moe import MuseSparkNvFp4FusedMoEMethod
from sglang.srt.layers.muse_spark_fp4_moe import MuseSpark1xFp4Experts
moe = MuseSpark1xMoE(None, 7, True, prefix="model.layers.7.mlp")
ex = moe.experts
res = {"tag": [getattr(ex, "_m0_capture_layer", None), getattr(ex, "_m0_capture_prefix", None)]}
res["dup"] = getattr(MuseSpark1xMoE(None, 7, True, prefix="draft.layers.7.mlp").experts, "_m0_capture_layer", None)
res["weights_ret"] = MuseSparkNvFp4FusedMoEMethod()._process_weights_for_marlin(ex)
class Norm(torch.nn.Module):
    def __init__(self):
        super().__init__(); self.n = 0; self.eps = 1e-6
    def forward(self, x):
        self.n += 1; return (x.float() * 0.5).to(torch.bfloat16)
    def _get_effective_weight(self):
        return torch.ones(32)
class PostNorm:
    eps, gain_center, weight = 1e-8, 1.0, torch.zeros(32)
    def _get_effective_weight(self):
        return torch.ones(32)
x = torch.randn(5, 32).to(torch.bfloat16); tw = torch.rand(5, 8); ids = torch.zeros(5, 8, dtype=torch.int32)
pre = Norm()
y = ex._forward_marlin(x, tw, ids, PostNorm(), pre_expert_norm=pre)
want = ((x.float() * 0.5).to(torch.bfloat16).float() * 3 + tw.sum()).to(torch.bfloat16)
res["same_output"] = bool(torch.equal(y.view(torch.int16), want.view(torch.int16)))
n_first = pre.n
torch.cuda.is_available = lambda: True
torch.cuda.is_current_stream_capturing = lambda: True
y2 = ex._forward_marlin(x, tw, ids, PostNorm(), pre_expert_norm=pre)
res["same_output_capturing"] = bool(torch.equal(y2.view(torch.int16), want.view(torch.int16)))
res["prenorm_calls"], res["orig_saw_none"] = [n_first, pre.n], list(ex.calls)
root = os.environ["M0_NUMERICS_CAPTURE"]
files = sorted(f for d in os.listdir(root) for f in os.listdir(os.path.join(root, d)))
res["files"] = files
res["samples"] = sum(f.startswith("sample_") for f in files)
print("PROBE " + json.dumps(res))
'''


def fixture_patches():
    tmp = Path(tempfile.mkdtemp(prefix="m0cap_patch_"))
    for rel, text in FAKE.items():
        (tmp / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp / rel).write_text(text)
    env = {k: v for k, v in os.environ.items() if k != "PYTHONHOME"}
    env.update(PYTHONPATH=f"{CAP}:{tmp}", CUDA_VISIBLE_DEVICES="", **{H.ENV: str(tmp / "cap")})
    r = subprocess.run([sys.executable, "-c", PATCH_PROBE], cwd=tmp, env=env, capture_output=True, text=True, timeout=300)
    line = next((ln for ln in r.stdout.splitlines() if ln.startswith("PROBE ")), None)
    res = json.loads(line[6:]) if line else {}
    check("patches: MuseSpark1xMoE tags its experts with (layer_idx 7, prefix)", res.get("tag") == [7, "model.layers.7.mlp"],
          f"({res.get('tag')} {r.stderr.strip()[-300:]})")
    check("patches: a second model reusing layer index 7 in one process is tagged 1007 (no file collisions)",
          res.get("dup") == 1007, f"({res.get('dup')})")
    check("patches: the weights hook records then returns the original's result",
          res.get("weights_ret") == "orig" and "weights.jsonl" in res.get("files", []) and "gscale_L07.pt" in res.get("files", []))
    check("patches: forward returns the original output bit for bit (eager and while capturing); the pre-norm runs once per "
          "call; the original is called without it", res.get("same_output") is True and res.get("same_output_capturing") is True
          and res.get("prenorm_calls") == [1, 2] and res.get("orig_saw_none") == [True, True],
          f"(pre-norm calls after 1 / 2 forwards {res.get('prenorm_calls')}, original saw pre_expert_norm=None {res.get('orig_saw_none')})")
    check("patches: one sample from the eager call, none while a CUDA graph is being captured", res.get("samples") == 1,
          f"({res.get('files')})")


# ---------------------------------------------------------------------------------------------- 8: launcher / client
def fixture_launcher_client():
    sh = M0 / "box/full_depth_8gpu.sh"
    r = subprocess.run(["bash", "-n", str(sh)], capture_output=True, text=True)
    check("launcher: bash -n", r.returncode == 0, r.stderr.strip())
    tmp = Path(tempfile.mkdtemp(prefix="m0cap_sh_"))
    for name, extra, needle in (("an absent image (with --numerics-capture-only)", ["--numerics-capture-only", "--image", "m0fixture/absent:never"], "absent locally"),
                                ("a bad --variant", ["--variant", "m0z"], "--variant m0c|m0b"),
                                ("a bad --capture-env", ["--capture-env", "PATH=/x"], "M0_CAPTURE_")):
        r = subprocess.run(["bash", str(sh), "--model", str(tmp), "--draft", str(tmp), *extra], capture_output=True, text=True, timeout=120)
        check(f"launcher refuses {name} (exit 2) before any work", r.returncode == 2 and needle in r.stderr,
              f"(rc {r.returncode}: {r.stderr.strip()[-120:]})")
    spec = importlib.util.spec_from_file_location("fdc_capfix", M0 / "box/full_depth_client.py")
    fdc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fdc)
    log = tmp / "server.log"
    log.write_text("".join(f"[fast-moe m0c] experts@{o}: fast path, prmt=1\n" for o in range(0, 256, 32) for _ in range(60)))
    import contextlib
    import io
    with contextlib.redirect_stdout(io.StringIO()):
        rc_c = fdc.layers(types.SimpleNamespace(log=str(log), expect="fast", layers=60, variant="m0c"))
        rc_b = fdc.layers(types.SimpleNamespace(log=str(log), expect="fast", layers=60))
    check("client layers: --variant m0c accepts 8 ranks x 60 m0c lines; the default (m0b) rejects them", rc_c == 0 and rc_b == 1,
          f"(m0c rc {rc_c}, default rc {rc_b})")


def main() -> int:
    fixture_rounding()
    w, x, ids, tw, eff, eps, os_ = fixture_synthetic_layer()
    fixture_pipeline(w, x, ids, tw, eff, eps, os_)
    fixture_env_unset()
    fixture_byte_bound()
    fixture_patches()
    fixture_launcher_client()
    bad = [n for n, ok in RESULTS if not ok]
    print(f"NUMERICS_CAPTURE_FIXTURES: {len(RESULTS) - len(bad)}/{len(RESULTS)} OK" + (f"; BAD: {bad}" if bad else ""), flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
