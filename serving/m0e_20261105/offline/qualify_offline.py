#!/usr/bin/env python3
"""Offline qualification of M0e (outside the patch; written 2026-11-05, NOT RUN). Each check needs an H200 except
`mutants --device cpu`. Run inside the judge image with PYTHONPATH=<M0e tree>/python:

  python3 qualify_offline.py <check> --out DIR [options]

  decode-ka     diagonal-weight known answers for each scale family (LUT, PRMT, PRMT + SC6): one nonzero code per
                weight row and one-hot inputs, so every GEMM has one product and no accumulation order: the kernel must
                equal the FP64 reference bit for bit. Covers every E2M1 code, the family's scale-byte range and distinct
                gate / up global scales.
  widths        the width and routing matrix: T = 1..64, the 20 graph buckets (8..256 step 8 on the judge's flags),
                385, 400, 768, 1024; mixed-route statistic and exact zero per width, and the iso block gates at T1024.
  handoffs      chunk handoffs: T = 383, 384, 385, 388, 416, 417, 767, 768, 769, 784, 1152 (main -> main -> small etc.).
  library-id    SHA256 of each loaded extension library and its effective build inputs, one JSON per rank; with
                --compare a.json b.json ..., all ranks must agree for each define tuple.
  guards        4 KiB sentinel pages around both banks and every scratch tensor (offline copies, not the production
                allocation), then repeated mixed calls: every sentinel byte must survive.
  soak          N repeats per width, queued and synced: every output bit-identical to the first.
  global-scale  real-weight items: the module's reference vs serving/m0_20261103/box/m0_box.py's independent reference
                (its own decode, BF16 rounding and stock global scales read from the checkpoint): bit for bit.
  mutants       the mutant matrix: each planted fault must be rejected by the check that owns it, and the known blind
                spots must pass (recorded, not hidden).
Each check writes <out>/<check>.json with "verdict": PASS / FAIL and every number it used.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import types
from pathlib import Path

GRAPH_BUCKETS = tuple(range(8, 257, 8))
WIDTHS = tuple(range(1, 65)) + GRAPH_BUCKETS + (385, 400, 768, 1024)
HANDOFFS = (383, 384, 385, 388, 416, 417, 767, 768, 769, 784, 1152)


def mods():
    from sglang.srt.layers.moe.muse_spark_wgs import admission, build, packing, runner, selftest

    return admission, build, packing, runner, selftest


def synthetic_layer(dev, *, scale_lo, scale_hi, seed=3):
    import torch

    gen = torch.Generator(device="cpu").manual_seed(seed)
    u8 = lambda *s: torch.randint(0, 256, s, generator=gen, dtype=torch.uint8).to(dev)  # noqa: E731
    sc = lambda *s: torch.randint(scale_lo, scale_hi + 1, s, generator=gen, dtype=torch.uint8).view(torch.float8_e4m3fn).to(dev)  # noqa: E731
    from sglang.srt.layers.muse_spark_layers import MuseSpark1xRMSNormWithInputScale

    with torch.device(dev):
        norm = MuseSpark1xRMSNormWithInputScale(4096, eps=1e-8, has_weight=True, is_post_norm=True, zero_centered_gamma=True,
                                                post_norm_gain_center_type="one", residual_id=4)
    norm = norm.to(torch.bfloat16)
    norm.precompute_effective_weight()
    return types.SimpleNamespace(gate_up_proj=u8(32, 8192, 2048), gate_up_proj_weight_scale=sc(32, 8192, 256), down_proj=u8(32, 4096, 2048),
                                 down_proj_weight_scale=sc(32, 4096, 256), gate_up_proj_weight_scale_2=torch.full((32, 2), 2.0**-9, device=dev),
                                 down_proj_weight_scale_2=torch.full((32,), 2.0**-9, device=dev), local_expert_offset=64,
                                 _modules={"post_expert_norm": norm}, global_num_experts=256)


def build_fast(layer):
    adm, bd, pk, rn, st = mods()
    s13, s2 = layer.gate_up_proj_weight_scale, layer.down_proj_weight_scale
    prmt = pk.scales_prmt_exact(s13, s2)
    sc6 = prmt and pk.scales_sc6_exact(s13, s2)
    defines = bd.kernel_defines(prmt=prmt, sc6=sc6)
    exts = tuple(bd.load_kernel(d, deadline=time.monotonic() + bd.BUILD_TIMEOUT_S) for d in defines)
    banks = pk.build_banks(layer, sc6=sc6)
    assert pk.verify_banks(layer, banks=banks, sc6=sc6) is None
    norm = layer._modules["post_expert_norm"]
    fast = rn.FastMoe(weights=adm._weight_slots(layer, banks=banks, norm_w=adm._kernel_norm_weight(norm)), local_start=64,
                      defines=defines, exts=exts, post_expert_norm=norm, device=layer.gate_up_proj.device)
    return fast, banks, sc6


def reference(layer, fast, x, ids, tw):
    st = mods()[4]
    return st._reference(layer=layer, x=x, ids=ids, tw=tw, gs13=fast.weights[2], gs2=fast.weights[5],
                         eff=1.0 + fast.weights[7].double(), lo=64, check_time=lambda s: None)


# ------------------------------------------------------------------------------------------------ checks
def check_decode_ka(a) -> dict:
    """One nonzero code per row and one-hot tokens: GEMM1 output = one dequantized weight x the global scale."""
    import torch

    rn = mods()[3]
    out = {"families": {}}
    for fam, (lo, hi) in {"lut": (0x01, 0x3F), "prmt": (0x08, 0x3F), "prmt_sc6": (0x40, 0x7E)}.items():
        layer = synthetic_layer("cuda", scale_lo=lo, scale_hi=hi)
        for t in (layer.gate_up_proj, layer.down_proj):
            t.zero_()
        rows = torch.arange(8192, device="cuda")
        k = rows % 4096
        layer.gate_up_proj[:, rows, k // 2] = ((rows % 16) << (4 * (k % 2))).to(torch.uint8)
        j = torch.arange(4096, device="cuda")
        layer.down_proj[:, j, j // 2] = (((j * 7) % 16) << (4 * (j % 2))).to(torch.uint8)
        layer.gate_up_proj_weight_scale_2 = torch.tensor([[2.0**-9, 2.0**-8]] * 32, device="cuda")
        fast, _, sc6 = build_fast(layer)
        x = torch.zeros((64, 4096), dtype=torch.bfloat16, device="cuda")
        x[torch.arange(64), torch.arange(64) * 61 % 4096] = 1.0
        ids = torch.full((64, 8), 200, dtype=torch.int32, device="cuda")
        ids[:, 0] = 64 + torch.arange(64, device="cuda") % 32
        tw = torch.full((64, 8), 0.125, device="cuda")
        got, ref = rn.run(fast, x=x, ids=ids, tw=tw), reference(layer, fast, x, ids, tw)
        diff = int((got.view(torch.int16) != ref.view(torch.int16)).sum())
        out["families"][fam] = {"sc6": sc6, "defines": [list(d) for d in fast.defines], "differing_elements": diff}
    out["verdict"] = "PASS" if all(f["differing_elements"] == 0 for f in out["families"].values()) else "FAIL"
    return out


def _mixed(T, fast, layer):
    import torch

    rn, st = mods()[3], mods()[4]
    x, ids, tw, n_local = st.mixed_batch(T, 256, 64, 4646 + T, "cuda")
    got, ref = rn.run(fast, x=x, ids=ids, tw=tw), reference(layer, fast, x, ids, tw)
    rec = {"T": T, "finite": bool(torch.isfinite(got.float()).all())}
    try:
        rec["mixed"] = st.mixed_statistic(out=got, ref=ref, ids=ids, tw=tw, lo=64, n_local=n_local)
    except st.AdmissionRejected as exc:
        rec["rejected"] = str(exc)
    return rec


def check_widths(a, widths=WIDTHS) -> dict:
    st = mods()[4]
    layer = synthetic_layer("cuda", scale_lo=0x40, scale_hi=0x48)
    fast, _, _ = build_fast(layer)
    rows = [_mixed(T, fast, layer) for T in widths]
    bad = [r for r in rows if "rejected" in r or not r["finite"] or not r["mixed"] < st.MIXED_BOUND]
    return {"rows": rows, "bound": st.MIXED_BOUND, "failing": bad, "verdict": "PASS" if not bad else "FAIL"}


def check_handoffs(a) -> dict:
    return check_widths(a, widths=HANDOFFS)


def check_library_id(a) -> dict:
    import torch

    adm, bd, pk, rn, st = mods()
    if a.compare:
        recs = [json.loads(Path(p).read_text()) for p in a.compare]
        keys = {k for r in recs for k in r["libraries"]}
        same = {k: len({r["libraries"].get(k, {}).get("sha256") for r in recs}) == 1 for k in keys}
        return {"compared": a.compare, "same": same, "verdict": "PASS" if all(same.values()) else "FAIL"}
    rec = {"device": torch.cuda.get_device_name(), "libraries": {}}
    for prmt, sc6 in ((False, False), (True, False), (True, True)):
        for d in bd.kernel_defines(prmt=prmt, sc6=sc6):
            ext = bd.load_kernel(d, deadline=time.monotonic() + bd.BUILD_TIMEOUT_S)
            path = Path(ext.__file__)
            rec["libraries"][" ".join(d)] = {"name": ext.__name__, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                                             "cuda_sha256": hashlib.sha256(bd.cuda_source().encode()).hexdigest()}
    rec["verdict"] = "RECORDED"
    return rec


def check_guards(a) -> dict:
    """Offline copies of the banks and scratch inside guarded allocations; production keeps its own allocations."""
    import torch

    rn = mods()[3]
    layer = synthetic_layer("cuda", scale_lo=0x40, scale_hi=0x48)
    fast, banks, _ = build_fast(layer)
    G = 4096
    pattern = torch.tensor([0xA5], dtype=torch.uint8, device="cuda")

    def guarded(t):
        raw = torch.empty(t.numel() * t.element_size() + 2 * G, dtype=torch.uint8, device="cuda")
        raw[:G], raw[-G:] = pattern, pattern
        inner = raw[G:G + t.numel() * t.element_size()]
        inner.copy_(t.contiguous().view(torch.uint8).view(-1))
        return raw, inner.view(t.dtype).view(t.shape)

    owners = []
    w = list(fast.weights)
    for idx in sorted({0, 3}):
        raw, inner = guarded(w[idx])
        owners.append(raw)
        w = [inner if s.data_ptr() == w[idx].data_ptr() else s for s in w]
    fast.weights = w
    sh = rn.shared_state(fast.device)
    scr = []
    for t in sh["scratch"]:
        raw, inner = guarded(t)
        owners.append(raw)
        scr.append(inner)
    sh["scratch"] = scr
    calls = [_mixed(T, fast, layer) for T in (8, 33, 400, 784) for _ in range(a.repeats)]
    torch.cuda.synchronize()
    intact = [bool((o[:G] == 0xA5).all() and (o[-G:] == 0xA5).all()) for o in owners]
    return {"allocations": len(owners), "intact": intact, "calls": len(calls), "verdict": "PASS" if all(intact) else "FAIL"}


def check_soak(a) -> dict:
    import torch

    rn, st = mods()[3], mods()[4]
    layer = synthetic_layer("cuda", scale_lo=0x40, scale_hi=0x48)
    fast, _, _ = build_fast(layer)
    rows = []
    for T in (1, 4, 8, 16, 32, 33, 128, 256, 400):
        x, ids, tw, _ = st.mixed_batch(T, 256, 64, 7 + T, "cuda")
        first = rn.run(fast, x=x, ids=ids, tw=tw).view(torch.int16).clone()
        queued = [rn.run(fast, x=x, ids=ids, tw=tw) for _ in range(a.repeats)]
        torch.cuda.synchronize()
        synced = []
        for _ in range(a.repeats // 10 or 1):
            synced.append(rn.run(fast, x=x, ids=ids, tw=tw))
            torch.cuda.synchronize()
        bad = sum(int((o.view(torch.int16) != first).sum()) for o in queued + synced)
        rows.append({"T": T, "replays": len(queued) + len(synced), "differing_elements": bad})
    return {"rows": rows, "verdict": "PASS" if all(r["differing_elements"] == 0 for r in rows) else "FAIL"}


def check_global_scale(a) -> dict:
    """Real-weight items (fetched as the box plan does): the module reference vs the qualification's independent one."""
    import importlib.util

    import torch

    spec = importlib.util.spec_from_file_location("m0_box", Path(a.repo) / "serving/m0_20261103/box/m0_box.py")
    B = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(B)
    rows = []
    for item in a.items:
        layer = torch.load(item, weights_only=True)  # a dict of one rank's tensors, prepared by the operator (never in git)
        ns = types.SimpleNamespace(**layer["tensors"], local_expert_offset=layer["lo"], _modules={"post_expert_norm": layer["norm"]})
        fast, _, _ = build_fast(ns)
        st = mods()[4]
        x, ids, tw = st._isolation(1024, 256, layer["lo"], 8024, "cuda")
        own = reference(ns, fast, x, ids, tw)
        ind = B.ref_models(ns, fast.weights[7], x, ids, tw, layer["lo"], torch.float64)["stock_scale"]
        rows.append({"item": Path(item).name, "differing_elements": int((own.view(torch.int16) != ind.view(torch.int16)).sum())})
    return {"rows": rows, "verdict": "PASS" if rows and all(r["differing_elements"] == 0 for r in rows) else "FAIL"}


def check_mutants(a) -> dict:
    """Kernel-path faults on a synthetic layer: the owning check must reject each; blind spots are recorded."""
    import torch

    adm, bd, pk, rn, st = mods()
    layer = synthetic_layer(a.device, scale_lo=0x40, scale_hi=0x48)
    fast, banks, sc6 = build_fast(layer)
    out = {}
    wa = banks[0].clone()
    banks[0][12345] ^= 0x10
    out["bank byte flipped after packing -> inverse repack"] = pk.verify_banks(layer, banks=banks, sc6=sc6) is not None
    banks[0].copy_(wa)
    per = wa.numel() // 32
    banks[0][:per], banks[0][per:2 * per] = wa[per:2 * per].clone(), wa[:per].clone()
    out["expert slots 0 and 1 swapped in the bank -> inverse repack"] = pk.verify_banks(layer, banks=banks, sc6=sc6) is not None
    banks[0].copy_(wa)
    x, ids, tw = st._isolation(1024, 256, 64, 8024, a.device)
    ref = reference(layer, fast, x, ids, tw)
    w = list(fast.weights)
    fast.weights = w[:2] + [layer.gate_up_proj_weight_scale_2[:, 1].to(torch.bfloat16).float()] + w[3:]
    bias, excess = st.block_stats(rn.run(fast, x=x, ids=ids, tw=tw), ref, blocks=32)
    out["BLIND SPOT (shared semantics): up column used as the w13 global scale passes the block gate"] = bool(
        ((bias.abs() < st.MAIN_BLOCK_BOUNDS[0]) & (excess < st.MAIN_BLOCK_BOUNDS[1])).all())
    fast.weights = w
    nw = w[7].clone()
    nw[401] = (nw.float()[401] + 0.5).to(torch.bfloat16)
    fast.weights = w[:7] + [nw] + w[8:]
    bias, excess = st.block_stats(rn.run(fast, x=x, ids=ids, tw=tw), ref, blocks=32)
    out["norm gain off by 0.5 on one channel -> block gate"] = bool(((bias.abs() >= st.MAIN_BLOCK_BOUNDS[0]) | (excess >= st.MAIN_BLOCK_BOUNDS[1])).any())
    fast.weights = w
    return {"cases": out, "verdict": "PASS" if all(out.values()) else "FAIL"}


CHECKS = {"decode-ka": check_decode_ka, "widths": check_widths, "handoffs": check_handoffs, "library-id": check_library_id,
          "guards": check_guards, "soak": check_soak, "global-scale": check_global_scale, "mutants": check_mutants}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("check", choices=sorted(CHECKS))
    ap.add_argument("--out", required=True)
    ap.add_argument("--repeats", type=int, default=100)
    ap.add_argument("--compare", nargs="*")
    ap.add_argument("--items", nargs="*", default=[])
    ap.add_argument("--repo", default=str(Path(__file__).resolve().parents[3]))
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    import torch

    torch.set_grad_enabled(False)
    res = CHECKS[a.check](a)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / f"{a.check}.json").write_text(json.dumps(res, indent=1, default=str) + "\n")
    print(f"{a.check}: {res['verdict']}")
    return 0 if res["verdict"] in ("PASS", "RECORDED") else 1


if __name__ == "__main__":
    sys.exit(main())
