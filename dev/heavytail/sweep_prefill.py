"""NEVER-SUBMIT. Four-items item 2 heavy-tailed sweep, prefill_layer (spec: four_items_merged_plan_2026-10-31.md).
usage: dev/gpurun .venv-judge/bin/python dev/heavytail/sweep_prefill.py CAND|none OUT.jsonl
Input: reference.generate_input(case) with the residual stream rebuilt as mean + shared structure + heavy-tailed noise
(heavy_tail.rows at the noise's own row RMS), attn_input = _rms(stream).bf16 as the generator does. Outliers ride on the noise.
Per case: spec numbers (ref BF16-Q, ref E4M3-Q vs FP32-Q gold, same experts) and check_implementation of pseudo-candidates
  ref_e4m3  = the reference with E4M3 queries (an exact FA3-FP8 SGLang-style path), its own routing
  ref_fp32q = the reference with FP32 queries, its own routing
and, when CAND is a file, the candidate (needs sm_90a for the board files: box only).
FAIL rule (merged plan, disagreement 2): non-finite, OR [check fails AND err(ours vs gold) > 2x err(E4M3 ref vs gold)].
Both far off gold = SPEC-LIMIT. Env HT_LIMIT=N: first N dists only (smoke).
"""
import importlib.util, json, math, os, sys, time
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[2]
P = REPO / "problems/prefill_layer"
sys.path.insert(0, str(P)); sys.path.insert(0, str(Path(__file__).parent))
import reference as R  # noqa: E402
import heavy_tail as HT  # noqa: E402
from checks import relative_l2  # noqa: E402

CASES = [dict(batch=1, ctx=0, layer="sliding", q_len=300, page=1),
         dict(batch=3, ctx=5000, layer="full", q_len=200, page=64)]


def stream_heavy(data, dist, seed):
    cfg = data["config"]; t, ql = cfg["tokens"], cfg["q_len"]; dev = data["stream"].device
    mean, shared = R._stream_basis(str(dev))
    g = torch.Generator(device=dev).manual_seed(104729 * seed + 3)
    coef = torch.randn((t, R.STREAM_RANK), generator=g, device=dev)
    scale = torch.ones((cfg["batch"], ql, 1), device=dev)
    if 1 < ql <= 8:
        scale[:, 1:] = R.DRAFT_SHARE
    scale = scale.reshape(t, 1)
    nscale = (1 - R.STREAM_SHARED * scale * scale).sqrt()
    noise = HT.rows(dist, nscale.reshape(-1), R.HIDDEN, seed, device=str(dev))
    s = scale * (R.STREAM_MEAN * mean + math.sqrt(R.STREAM_SHARED / R.STREAM_RANK) * coef @ shared) + noise
    return s


def raw_of(hidden, stream, ids, k, v):
    return torch.cat([p.contiguous().view(torch.uint8).reshape(-1) for p in (hidden, stream, ids, k, v)])


def pseudo(data, w, qd):
    fr = R.ref_front(data, w, qd)
    ids = fr["biased"].topk(R.TOP_K, dim=-1).indices.to(torch.int32)
    h, s = R.ref_back(fr, w, ids)
    return raw_of(h, s, ids, fr["k_new"], fr["v_new"])


def main():
    cand, out_path = sys.argv[1], sys.argv[2]
    assert not os.path.exists(out_path), "exists: " + out_path
    only = os.environ.get("HT_LIMIT")
    dists = HT.DISTS[: int(only)] if only else HT.DISTS
    w = R.generate_weights(R.WEIGHTS_SEED)
    mod = st = None
    if cand != "none":
        spec = importlib.util.spec_from_file_location("cand", cand); mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod); st = mod.prepare({k: v.clone() for k, v in w.items()}); torch.cuda.synchronize()
    f = open(out_path, "x"); t0 = time.time()
    for ci, case in enumerate(CASES):
        c = {**case, "seed": 0}; c["local_start"] = R.case_fields(c, w)["local_start"]
        for seed in HT.SEEDS:
            for dist in dists:
                data = R.generate_input(**{**c, "seed": 1000 + seed})
                data["stream"] = stream_heavy(data, dist, seed)
                data["attn_input"] = R._rms(data["stream"]).to(torch.bfloat16)
                alpha1, _ = R.residual_coefficients(w["attn_residual_gate"])
                alpha2, _ = R.residual_coefficients(w["ffn_residual_gate"])
                carried = alpha1 * alpha2 * data["stream"].float()
                fb = R.ref_front(data, w)
                ids = fb["biased"].topk(R.TOP_K, dim=-1).indices.to(torch.int32)
                hb, sb = R.ref_back(fb, w, ids)
                he, se = R.ref_back(R.ref_front(data, w, torch.float8_e4m3fn), w, ids)
                fg = R.ref_front(data, w, torch.float32)
                hg, sg = R.ref_back(fg, w, ids)
                gold_route_ok = R.check_routing(fg["biased"].topk(R.TOP_K, dim=-1).indices.to(torch.int32),
                                                fb["biased"], fb["local_start"]) is None
                e4 = relative_l2(se - carried, sb - carried)
                row = dict(problem="prefill_layer", case=ci, seed=seed, dist=dist,
                           bound_update=R.query_precision_bound(e4, R.FP8_QUERY_FACTOR, R.FP8_QUERY_FLOOR, R.REL_L2_TOL),
                           e4m3_vs_ref_update=e4,
                           ref_vs_gold_update=relative_l2(sb - carried, sg - carried),
                           e4m3_vs_gold_update=relative_l2(se - carried, sg - carried),
                           ref_vs_gold_hidden=relative_l2(hb, hg), e4m3_vs_gold_hidden=relative_l2(he, hg),
                           gold_routing_accepted=gold_route_ok, finite_ref=bool(torch.isfinite(sb).all()))
                for name, qd in (("ref_e4m3", torch.float8_e4m3fn), ("ref_fp32q", torch.float32)):
                    ok, msg = R.check_implementation(data, pseudo(data, w, qd), w)
                    row[name + "_ok"] = bool(ok); row[name + "_msg"] = msg[:160]
                if mod is not None:
                    out = mod.kernel_fn(data, st); torch.cuda.synchronize()
                    raw = R.collect(data, out)
                    ok, msg = R.check_implementation(data, raw, w)
                    hid, strm = R.unpack(raw, data["config"])[:2]
                    fin = bool(torch.isfinite(strm).all() and torch.isfinite(hid.float()).all())
                    eg = relative_l2(strm - carried, sg - carried) if fin else None
                    row.update(cand_ok=bool(ok), cand_msg=msg[:160], cand_finite=fin, cand_vs_gold_update=eg,
                               cand_FAIL=(not fin) or (not ok and eg > 2 * row["e4m3_vs_gold_update"]))
                f.write(json.dumps(row) + "\n"); f.flush()
                del data; torch.cuda.empty_cache()
            print(f"case {ci} seed {seed} done {time.time() - t0:.0f}s", flush=True)
    f.close()


if __name__ == "__main__":
    main()
