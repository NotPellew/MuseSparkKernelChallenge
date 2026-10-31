import json, sys, os
d = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
J = {k: json.load(open(f"{d}/{k}.json")) for k in ("qp_cold", "qp_warm", "q_cold")}
for k, r in J.items():
    print(f"{k}: md5 {r['cand_md5']} cache builds before {r['cache_builds_before']} after {r['cache_builds_after']} | prewarm {r['prewarm_s']:.1f} s ok={r['prewarm_ok']} | "
          f"after-prewarm in-process (81 cases, 3 weight seeds, compiles forbidden) {r['inproc_after_prewarm_s']:.1f} s, first _marlin_experts {r['experts_first_call_s']:.2f} s | "
          f"{r['n']} cases all_pass={r['all_pass']} worst rel {r['worst_rel']:.3e} (tol {r['tol']}) | rng cpu/cuda unchanged {r['rng_cpu_unchanged']}/{r['rng_cuda_unchanged']} | "
          f"env changed beyond sglang import {r['env_changed_beyond_sglang_import']} | children {r['child_procs_seen_during_prewarm']}")
    for dist in ("normal", "outliers", "student_t3"):
        rs = [x for x in r["rows"] if x["dist"] == dist]
        print(f"   {dist}: n={len(rs)} worst rel {max(x['rel'] for x in rs):.3e} max|x| {max(x['xmax'] for x in rs):.1f} all finite {all(x['finite'] for x in rs)}")
h = {k: [x["sha"] for x in r["rows"]] for k, r in J.items()}
print("bitwise identical outputs qp_cold vs qp_warm:", h["qp_cold"] == h["qp_warm"], f"({sum(a==b for a,b in zip(h['qp_cold'],h['qp_warm']))}/{len(h['qp_cold'])})")
print("bitwise identical outputs qp_cold vs q_cold :", h["qp_cold"] == h["q_cold"], f"({sum(a==b for a,b in zip(h['qp_cold'],h['q_cold']))}/{len(h['qp_cold'])})")
pw = max(J["qp_cold"]["prewarm_s"], J["q_cold"]["prewarm_s"])
print(f"local cold prewarm max {pw:.1f} s = {100*pw/300:.0f} % of the 300 s prepare budget")
