"""Judge-like routing statistics for the energy inventory (counts only; no kernel runs).

For bs in {1, 8, 16, 32, 128, 256}: the judge's own seed and N_SEEDS random seeds (dist normal, rank busiest, ep8), the WGS job
split of c1b's route() (expert with tot > 8 tokens -> ceil(tot / FT_T) jobs of <= FT_T = 64 tokens, else one job; every job
streams the expert's full weights: phase A 32 x 16 x 36 KB + phase B 16 x 16 x 36 KB = 28.3 MB), the MID split (tot > 8 ->
ceil(tot / 8) jobs, each re-streaming the expert; MID serves bs 9..16 on the kernel track only), padded rows (8 per job),
wgmma N columns (8 * ceil(cnt / 8)) and the share of MMA columns that are padding.
"""
import json
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "problems", "moe_w4a16"))
import torch  # noqa: E402
import reference  # noqa: E402

JUDGE_SEEDS = {1: 8498658049937637325, 8: 8498727295477810651, 16: 8498681131784361766, 32: 8498704213631086208,
               128: 8498750377324535095, 256: 8498773459171259540}
UNIT = 36864
EXPERT_BYTES = (32 * 16 + 16 * 16) * UNIT
FT_T, SK_T = 64, 8
N_SEEDS = int(os.environ.get("RS_SEEDS", "200"))


def stats_for(ids, lo=0, n=32):
    loc = ids.flatten()
    loc = loc[(loc >= lo) & (loc < lo + n)] - lo
    cnt = torch.bincount(loc, minlength=n).tolist()
    touched = [c for c in cnt if c > 0]
    wgs_jobs = []
    for c in touched:
        if c > SK_T:
            k = (c + FT_T - 1) // FT_T
            wgs_jobs += [min(FT_T, c - q * FT_T) for q in range(k)]
        else:
            wgs_jobs.append(c)
    mid_jobs = sum((c + SK_T - 1) // SK_T for c in touched)
    ncol = sum(8 * ((j + 7) // 8) for j in wgs_jobs)
    return {"local_routes": sum(touched), "experts": len(touched), "max_tok": max(touched) if touched else 0,
            "wgs_jobs": len(wgs_jobs), "wgs_extra_jobs": len(wgs_jobs) - len(touched),
            "wgs_bytes_MB": len(wgs_jobs) * EXPERT_BYTES / 1e6, "unique_bytes_MB": len(touched) * EXPERT_BYTES / 1e6,
            "mid_extra_jobs": mid_jobs - len(touched), "mma_pad_frac": 1 - sum(wgs_jobs) / ncol if ncol else 0.0,
            "tok_per_job_med": statistics.median(wgs_jobs) if wgs_jobs else 0}


def main():
    out = {}
    for bs, js in JUDGE_SEEDS.items():
        d = reference.generate_input(bs, "ep8", seed=js, dist="normal", device="cuda")
        lo = d["config"]["local_start"]
        judge = stats_for(d["topk_ids"].cpu(), lo)
        rows = []
        for s in range(N_SEEDS):
            d = reference.generate_input(bs, "ep8", seed=1000 + 7919 * s + bs, dist="normal", device="cuda")
            rows.append(stats_for(d["topk_ids"].cpu(), d["config"]["local_start"]))
        agg = {k: {"mean": statistics.mean(r[k] for r in rows), "p10": sorted(r[k] for r in rows)[len(rows) // 10],
                   "p90": sorted(r[k] for r in rows)[(9 * len(rows)) // 10]} for k in rows[0]}
        agg["frac_with_wgs_split"] = sum(1 for r in rows if r["wgs_extra_jobs"] > 0) / len(rows)
        agg["extra_bytes_share_mean"] = statistics.mean(r["wgs_extra_jobs"] / max(1, r["wgs_jobs"]) for r in rows)
        out[f"bs{bs}"] = {"judge_seed": judge, "random_seeds": agg}
        print(f"bs{bs}: judge {json.dumps(judge)}")
        print(f"   seeds: extra WGS jobs mean {agg['wgs_extra_jobs']['mean']:.2f} (split in {agg['frac_with_wgs_split']:.0%}), "
              f"extra-bytes share {agg['extra_bytes_share_mean']:.3f}, experts {agg['experts']['mean']:.1f}, "
              f"routes {agg['local_routes']['mean']:.1f}, mma pad {agg['mma_pad_frac']['mean']:.3f}, MID extra {agg['mid_extra_jobs']['mean']:.2f}")
    json.dump(out, open(os.path.join(HERE, "routing_stats.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
