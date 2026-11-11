#!/usr/bin/env python3
"""SCAFFOLDING, NOT COVERAGE: offline qualification code for M0e (outside the patch; v2 2026-11-05, NEVER RUN).

Nothing in this file has executed on a GPU. No result from it exists, and no finding is discharged by it. Its v1 defects
(REVIEW_sol.md "Offline code") are fixed below, but the fixes are themselves unrun. Before any of it counts, it needs its
own review and a separate run with Yannic's yes (REPORT.md section 6). Each check needs an H200. Run inside the judge
image with PYTHONPATH=<M0e tree>/python:

  python3 qualify_offline.py <check> --out DIR [options]

  decode-ka     diagonal-weight known answers per scale family (LUT, PRMT, PRMT + SC6): one nonzero code per weight row
                and one-hot tokens, so every GEMM has one product and no accumulation order; kernel == FP64 reference bit
                for bit. Distinct gate / up global scales (stock uses the gate column only).
  widths        the mixed-route statistic and the exact-zero rule per width: T = 1..64, 8..256 step 8, 385, 400, 768, 1024.
                Widths whose rows are all without a local route only test exact zero (recorded as "all_empty").
                It runs no iso block gate (production admission runs those at T1024 and 32 x T32).
  handoffs      the same at chunk handoffs: T = 383, 384, 385, 388, 416, 417, 767, 768, 769, 784, 1152.
  library-id    per rank (--rank): SHA256 of each of the six loaded extension libraries. --compare: exactly --ranks records,
                one per rank 0..ranks-1, each with exactly the six expected define tuples, names, 64-hex hashes and M0d's
                CUDA SHA256, and the same library hash on every rank.
  guards        4 KiB sentinel pages around offline copies of both banks and every scratch tensor, then repeated mixed
                calls: every sentinel byte must survive (offline copies, not the production allocation).
  soak          per width: one CUDA graph captured around the runner, --repeats queued replays compared on device to the
                first eager output, then --synced replays each followed by a sync. Retained M0d shape: 2,000 queued + 48
                synced per run at T1/4/8/16/32/128/256 (the retained default/swapped pairing is not reproduced).
  global-scale  real-weight items (artifact contract below): the module reference vs serving/m0_20261103/box/m0_box.py's
                independent reference, given the norm's own effective gain: bit for bit.
  mutants       each planted fault must be rejected by the check that owns it; the shared-semantics blind spot is
                demonstrated with distinct gate / up global scales and recorded, not hidden.

Artifact contract for global-scale (--items): torch.save of a dict holding only tensors and ints, loadable with
weights_only=True: {"tensors": {gate_up_proj, gate_up_proj_weight_scale, gate_up_proj_weight_scale_2, down_proj,
down_proj_weight_scale, down_proj_weight_scale_2}, "lo": local expert offset, "norm_effective_weight": BF16 [4096]}.
Prepared by the operator from fetched weights; never in git.
Each check writes <out>/<check>.json with "verdict" PASS / FAIL / RECORDED and every number it used.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
import types
from pathlib import Path

GRAPH_BUCKETS = tuple(range(8, 257, 8))
WIDTHS = tuple(range(1, 65)) + GRAPH_BUCKETS + (385, 400, 768, 1024)
HANDOFFS = (383, 384, 385, 388, 416, 417, 767, 768, 769, 784, 1152)
SOAK_WIDTHS = (1, 4, 8, 16, 32, 128, 256)
M0D_CUDA_SHA256 = "2db4a3d21f1749b30023520bc98abe5d71ad13d96af195c54c8279e9a94ec527"
M0D_CUDA_SHA1_TAG = "43628f2d"
GS_GATE, GS_UP = 2.0**-9, 2.0**-8  # distinct on purpose: a mutant that swaps them must change the numbers


def mods():
    from sglang.srt.layers.moe.muse_spark_wgs import admission, build, packing, runner, selftest

    return admission, build, packing, runner, selftest


def make_norm(dev, eff_bf16):
    """The real post-expert norm (zero-centred, gain centre one) with a given effective weight; never torch.empty."""
    import torch
    from sglang.srt.layers.muse_spark.muse_spark_layers import MuseSpark1xRMSNormWithInputScale  # v17: moved (297e54fd)

    with torch.device(dev):
        norm = MuseSpark1xRMSNormWithInputScale(4096, eps=1e-8, has_weight=True, is_post_norm=True, zero_centered_gamma=True,
                                                post_norm_gain_center_type="one", residual_id=4)
    norm = norm.to(torch.bfloat16)
    with torch.no_grad():
        norm.weight.copy_((eff_bf16.float() - norm.gain_center).to(torch.bfloat16))
    norm.precompute_effective_weight()
    assert torch.equal(norm._get_effective_weight().to(torch.bfloat16), eff_bf16.to(dev, torch.bfloat16)), "norm gain not exact"
    return norm


def synthetic_layer(dev, *, scale_lo, scale_hi, seed=3, lo=64):
    import torch

    gen = torch.Generator(device="cpu").manual_seed(seed)
    u8 = lambda *s: torch.randint(0, 256, s, generator=gen, dtype=torch.uint8).to(dev)  # noqa: E731
    sc = lambda *s: torch.randint(scale_lo, scale_hi + 1, s, generator=gen, dtype=torch.uint8).view(torch.float8_e4m3fn).to(dev)  # noqa: E731
    # Effective gain 1 + small BF16 offsets: finite, inside the kernel norm contract (1 + w' == eff exactly).
    eff = (1.0 + (torch.randn(4096, generator=gen) * 0.05).to(torch.bfloat16).float()).to(torch.bfloat16)
    return types.SimpleNamespace(gate_up_proj=u8(32, 8192, 2048), gate_up_proj_weight_scale=sc(32, 8192, 256), down_proj=u8(32, 4096, 2048),
                                 down_proj_weight_scale=sc(32, 4096, 256),
                                 gate_up_proj_weight_scale_2=torch.tensor([[GS_GATE, GS_UP]] * 32, device=dev),
                                 down_proj_weight_scale_2=torch.full((32,), 2.0**-9, device=dev), local_expert_offset=lo,
                                 _modules={"post_expert_norm": make_norm(dev, eff)}, global_num_experts=256)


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
    norm_w = adm._kernel_norm_weight(norm)
    assert norm_w is not None, "norm gain outside the kernel contract"
    fast = rn.FastMoe(weights=adm._weight_slots(layer, banks=banks, norm_w=norm_w), local_start=layer.local_expert_offset,
                      defines=defines, exts=exts, post_expert_norm=norm, device=layer.gate_up_proj.device)
    return fast, banks, sc6


def reference(layer, fast, x, ids, tw, *, gs13=None):
    st = mods()[4]
    return st._reference(layer=layer, x=x, ids=ids, tw=tw, gs13=fast.weights[2] if gs13 is None else gs13, gs2=fast.weights[5],
                         eff=1.0 + fast.weights[7].double(), lo=layer.local_expert_offset, check_time=lambda s: None)


# ------------------------------------------------------------------------------------------------ checks
def check_decode_ka(a) -> dict:
    """One nonzero code per row and one-hot tokens: GEMM1 output = one dequantized weight x the global scale."""
    import torch

    rn = mods()[3]
    out = {"families": {}}
    for fam, (s_lo, s_hi) in {"lut": (0x01, 0x3F), "prmt": (0x08, 0x3F), "prmt_sc6": (0x40, 0x7E)}.items():
        layer = synthetic_layer("cuda", scale_lo=s_lo, scale_hi=s_hi)
        lo = layer.local_expert_offset
        for t in (layer.gate_up_proj, layer.down_proj):
            t.zero_()
        rows = torch.arange(8192, device="cuda")
        k = rows % 4096
        layer.gate_up_proj[:, rows, k // 2] = ((rows % 16) << (4 * (k % 2))).to(torch.uint8)
        j = torch.arange(4096, device="cuda")
        layer.down_proj[:, j, j // 2] = (((j * 7) % 16) << (4 * (j % 2))).to(torch.uint8)
        fast, _, sc6 = build_fast(layer)
        x = torch.zeros((64, 4096), dtype=torch.bfloat16, device="cuda")
        x[torch.arange(64), torch.arange(64) * 61 % 4096] = 1.0
        ids = torch.full((64, 8), (lo + 136) % 256, dtype=torch.int32, device="cuda")  # a non-local expert
        ids[:, 0] = lo + torch.arange(64, device="cuda") % 32
        tw = torch.full((64, 8), 0.125, device="cuda")
        got, ref = rn.run(fast, x=x, ids=ids, tw=tw), reference(layer, fast, x, ids, tw)
        diff = int((got.view(torch.int16) != ref.view(torch.int16)).sum())
        out["families"][fam] = {"sc6": sc6, "defines": [list(d) for d in fast.defines], "differing_elements": diff}
    out["verdict"] = "PASS" if all(f["differing_elements"] == 0 for f in out["families"].values()) else "FAIL"
    return out


def _mixed(T, fast, layer):
    import torch

    rn, st = mods()[3], mods()[4]
    lo = layer.local_expert_offset
    x, ids, tw, n_local = st.mixed_batch(T, 256, lo, 4646 + T, "cuda")
    got, ref = rn.run(fast, x=x, ids=ids, tw=tw), reference(layer, fast, x, ids, tw)
    rec = {"T": T, "finite": bool(torch.isfinite(got.float()).all()), "rows_with_local_route": int((n_local > 0).sum()),
           "all_empty": bool((n_local == 0).all())}
    try:
        # All-empty widths: mixed_statistic checks exact zero and returns 0.0 (no reduction over an empty set).
        rec["mixed"] = st.mixed_statistic(out=got, ref=ref, ids=ids, tw=tw, lo=lo, n_local=n_local)
    except st.AdmissionRejected as exc:
        rec["rejected"] = str(exc)
    return rec


def check_widths(a, widths=WIDTHS) -> dict:
    st = mods()[4]
    layer = synthetic_layer("cuda", scale_lo=0x40, scale_hi=0x48)
    fast, _, _ = build_fast(layer)
    rows = [_mixed(T, fast, layer) for T in widths]
    bad = [r for r in rows if "rejected" in r or not r["finite"] or not r["mixed"] < st.MIXED_BOUND]
    return {"rows": rows, "bound": st.MIXED_BOUND, "failing": bad, "all_empty_widths": [r["T"] for r in rows if r["all_empty"]],
            "verdict": "PASS" if not bad else "FAIL"}


def check_handoffs(a) -> dict:
    return check_widths(a, widths=HANDOFFS)


def _expected_name(defines) -> str:
    """Recomputed here, not taken from build.py: defines (+ DQ7), M0d's CUDA sha1 tag, sm_90a."""
    d = list(defines) + ([] if "-DOKC_DQ7=1" in defines else ["-DOKC_DQ7=1"])
    tag = "_".join(x.replace("=", "").replace("-D", "").lower() for x in d) or "main"
    if len(tag) > 100:
        tag = "h" + hashlib.sha1(tag.encode()).hexdigest()[:16]
    return f"sgl_msfm_m0d_{M0D_CUDA_SHA1_TAG}_{tag}_sm90a"


def _expected_libraries(bd) -> dict:
    keys = {}
    for prmt, sc6 in ((False, False), (True, False), (True, True)):
        for d in bd.kernel_defines(prmt=prmt, sc6=sc6):
            keys[" ".join(d)] = d
    assert len(keys) == 6, keys
    return keys


def check_library_id(a) -> dict:
    import torch

    bd = mods()[1]
    expected = _expected_libraries(bd)
    if a.compare:
        recs = [json.loads(Path(p).read_text()) for p in a.compare]
        problems = []
        ranks = sorted(r.get("rank", -1) for r in recs)
        if ranks != list(range(a.ranks)):
            problems.append(f"want one record per rank 0..{a.ranks - 1}, got ranks {ranks}")
        for r in recs:
            libs = r.get("libraries") or {}
            if set(libs) != set(expected):
                problems.append(f"rank {r.get('rank')}: library set {sorted(libs)} is not the six expected builds")
            for k, v in libs.items():
                if not re.fullmatch(r"[0-9a-f]{64}", str(v.get("sha256", ""))) or v.get("cuda_sha256") != M0D_CUDA_SHA256:
                    problems.append(f"rank {r.get('rank')} {k}: bad hash or not M0d's CUDA")
                if v.get("name") != v.get("expected_name"):
                    problems.append(f"rank {r.get('rank')} {k}: loaded {v.get('name')}, expected {v.get('expected_name')}")
        same = {k: len({(r.get("libraries") or {}).get(k, {}).get("sha256") for r in recs}) == 1 for k in expected}
        problems += [f"{k}: library hash differs across ranks" for k, ok in same.items() if not ok]
        return {"compared": a.compare, "same": same, "problems": problems, "verdict": "PASS" if not problems else "FAIL"}
    if a.rank is None:
        raise SystemExit("library-id needs --rank in record mode")
    rec = {"rank": a.rank, "device": torch.cuda.get_device_name(), "libraries": {}}
    for key, d in expected.items():
        ext = bd.load_kernel(d, deadline=time.monotonic() + bd.BUILD_TIMEOUT_S)
        path = Path(ext.__file__)
        rec["libraries"][key] = {"name": ext.__name__, "expected_name": _expected_name(d),
                                 "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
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
    """Captured CUDA graph, queued replays compared on device (no per-replay sync), then synced replays."""
    import torch

    rn, st = mods()[3], mods()[4]
    layer = synthetic_layer("cuda", scale_lo=0x40, scale_hi=0x48)
    fast, _, _ = build_fast(layer)
    rows = []
    for T in SOAK_WIDTHS:
        x, ids, tw, _ = st.mixed_batch(T, 256, layer.local_expert_offset, 7 + T, "cuda")
        first = rn.run(fast, x=x, ids=ids, tw=tw).view(torch.int16).clone()
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):  # torch's capture recipe: warm up on a side stream first
            for _ in range(3):
                rn.run(fast, x=x, ids=ids, tw=tw)
        torch.cuda.current_stream().wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = rn.run(fast, x=x, ids=ids, tw=tw)
        bad_q = torch.zeros((), dtype=torch.int64, device="cuda")
        for _ in range(a.repeats):
            graph.replay()
            bad_q += (out.view(torch.int16) != first).sum()
        torch.cuda.synchronize()
        bad_s = 0
        for _ in range(a.synced):
            graph.replay()
            torch.cuda.synchronize()
            bad_s += int((out.view(torch.int16) != first).sum())
        rows.append({"T": T, "queued_replays": a.repeats, "synced_replays": a.synced, "queued_differing": int(bad_q),
                     "synced_differing": bad_s})
    ok = all(r["queued_differing"] == 0 and r["synced_differing"] == 0 for r in rows)
    return {"rows": rows, "verdict": "PASS" if ok else "FAIL"}


def check_global_scale(a) -> dict:
    """Real-weight items in the contract above: the module reference vs the qualification's independent one."""
    import importlib.util

    import torch

    spec = importlib.util.spec_from_file_location("m0_box", Path(a.repo) / "serving/m0_20261103/box/m0_box.py")
    B = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(B)
    st = mods()[4]
    rows = []
    for item in a.items:
        d = torch.load(item, weights_only=True, map_location="cuda")
        eff = d["norm_effective_weight"].to("cuda", torch.bfloat16)
        ns = types.SimpleNamespace(**d["tensors"], local_expert_offset=int(d["lo"]), global_num_experts=256,
                                   _modules={"post_expert_norm": make_norm("cuda", eff)})
        fast, _, _ = build_fast(ns)
        x, ids, tw = st._isolation(1024, 256, ns.local_expert_offset, 8024, "cuda")
        own = reference(ns, fast, x, ids, tw)
        # ref_models takes the EFFECTIVE gain (BF16), read from the norm itself, not the kernel's w' = eff - 1 slot.
        ind = B.ref_models(ns, eff, x, ids, tw, ns.local_expert_offset, torch.float64)["stock_scale"]
        rows.append({"item": Path(item).name, "lo": ns.local_expert_offset,
                     "differing_elements": int((own.view(torch.int16) != ind.to(torch.bfloat16).view(torch.int16)).sum())})
    return {"rows": rows, "verdict": "PASS" if rows and all(r["differing_elements"] == 0 for r in rows) else "FAIL"}


def check_mutants(a) -> dict:
    """Kernel-path faults on a synthetic layer: the owning check must reject each; the blind spot is recorded."""
    import torch

    adm, bd, pk, rn, st = mods()
    layer = synthetic_layer("cuda", scale_lo=0x40, scale_hi=0x48)
    fast, banks, sc6 = build_fast(layer)
    lo = layer.local_expert_offset
    out = {}
    wa = banks[0].clone()
    banks[0][12345] ^= 0x10
    out["bank byte flipped after packing -> inverse repack rejects"] = pk.verify_banks(layer, banks=banks, sc6=sc6) is not None
    banks[0].copy_(wa)
    per = wa.numel() // 32
    banks[0][:per], banks[0][per:2 * per] = wa[per:2 * per].clone(), wa[:per].clone()
    out["expert slots 0 and 1 swapped in the bank -> inverse repack rejects"] = pk.verify_banks(layer, banks=banks, sc6=sc6) is not None
    banks[0].copy_(wa)
    x, ids, tw = st._isolation(1024, 256, lo, 8024, "cuda")
    ref = reference(layer, fast, x, ids, tw)
    w = list(fast.weights)
    up = layer.gate_up_proj_weight_scale_2[:, 1].to(torch.bfloat16).float().contiguous()
    out["control: gate and up global scales differ, so the swap below is not a no-op"] = bool((up != w[2]).all())
    fast.weights = w[:2] + [up] + w[3:]
    got = rn.run(fast, x=x, ids=ids, tw=tw)

    def rejected(o, r):
        bias, excess = st.block_stats(o, r, blocks=32)
        return bool(((bias.abs() >= st.MAIN_BLOCK_BOUNDS[0]) | (excess >= st.MAIN_BLOCK_BOUNDS[1])).any())

    out["up column as the w13 global scale in the kernel only -> block gate rejects"] = rejected(got, ref)
    out["RECORDED BLIND SPOT: kernel and reference share the up column -> block gate passes (True = blind spot present)"] = (
        not rejected(got, reference(layer, fast, x, ids, tw, gs13=up)))
    fast.weights = w
    nw = w[7].clone()
    nw[401] = (nw.float()[401] + 0.5).to(torch.bfloat16)
    fast.weights = w[:7] + [nw] + w[8:]
    out["norm gain off by 0.5 on one channel -> block gate rejects"] = rejected(rn.run(fast, x=x, ids=ids, tw=tw), ref)
    fast.weights = w
    must = {k: v for k, v in out.items() if not k.startswith("RECORDED")}
    return {"cases": out, "verdict": "PASS" if all(must.values()) else "FAIL"}


CHECKS = {"decode-ka": check_decode_ka, "widths": check_widths, "handoffs": check_handoffs, "library-id": check_library_id,
          "guards": check_guards, "soak": check_soak, "global-scale": check_global_scale, "mutants": check_mutants}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("check", choices=sorted(CHECKS))
    ap.add_argument("--out", required=True)
    ap.add_argument("--repeats", type=int, default=2000)
    ap.add_argument("--synced", type=int, default=48)
    ap.add_argument("--compare", nargs="*")
    ap.add_argument("--rank", type=int)
    ap.add_argument("--ranks", type=int, default=8)
    ap.add_argument("--items", nargs="*", default=[])
    ap.add_argument("--repo", default=str(Path(__file__).resolve().parents[3]))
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
