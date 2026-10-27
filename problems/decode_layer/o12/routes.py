"""Attention route per case (scored shapes + the 13 tests + nearby). usage: python routes.py <cand.py>"""
import sys
import torch
sys.path.insert(0, "/home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/decode_layer")
import local_check as lc  # noqa: E402
import reference as R  # noqa: E402
mod = lc.load_module(sys.argv[1])
if hasattr(mod, "CZ_CORES"):
    mod.CZ_CORES = False
w = R.generate_weights(R.WEIGHTS_SEED)
state = mod.prepare({k: v.clone() for k, v in w.items()})
SC = [f"batch {b}, ctx 80000, layer {l}, page 1{', q_len 8' if q else ''}{', spread agentic' if b > 1 else ''}, dist soft"
      for q in (0, 1) for b in (1, 16, 32) for l in ("sliding", "full")]
TE = ["batch 1, ctx 10, layer sliding", "batch 1, ctx 3000, layer full", "batch 8, ctx 2047, layer sliding",
      "batch 9, ctx 5000, layer sliding, spread mixed, page 1", "batch 3, ctx 6000, layer full, q_len 8, dist outliers",
      "batch 5, ctx 5000, layer sliding, q_len 8, spread mixed, page 1", "batch 33, ctx 20000, layer full, spread mixed, page 1",
      "batch 2, ctx 300000, layer sliding, q_len 8", "batch 1, ctx 1048576, layer full, q_len 8",
      "batch 4, ctx 7000, layer sliding, q_len 8, page 1, kv_scale 0.015625", "batch 1, ctx 80000, layer full, dist soft, page 1",
      "batch 4, ctx 6000, layer sliding, q_len 8, dist soft", "batch 16, ctx 20000, layer full, spread mixed, dist soft, page 1"]
NB = ["batch 32, ctx 2000, layer full, page 1", "batch 32, ctx 2000, layer full, page 1, kv_scale 0.015625",
      "batch 33, ctx 2000, layer full, page 1", "batch 32, ctx 5000, layer full, spread mixed, page 1",
      "batch 24, ctx 60000, layer full, page 1, spread agentic, dist soft", "batch 16, ctx 100000, layer full, page 1, spread agentic, dist soft",
      "batch 32, ctx 100000, layer sliding, page 1, spread agentic, dist soft", "batch 17, ctx 80000, layer full, page 1, spread agentic, dist soft",
      "batch 32, ctx 80000, layer full, page 16, spread agentic, dist soft", "batch 1, ctx 80000, layer sliding, page 1, dist soft",
      "batch 8, ctx 80000, layer full, page 1, spread agentic, dist soft", "batch 64, ctx 20000, layer full, page 1, spread agentic"]
for tag, cases in (("scored", SC), ("test", TE), ("nearby", NB)):
    for c in cases:
        case = lc.parse_case(c, 1)
        if case["ctx"] * case["batch"] > 4_000_000:
            print(f"{tag:6s} (skipped, large) {c}")
            continue
        d = R.generate_input(**case)
        T = d["config"]["tokens"]
        plan = mod._plan_for(state, T)
        ch = mod._attn_choice(state, d["config"], d["page_table"].shape, plan)
        print(f"{tag:6s} T{T:<4d} {str(ch)[:60]:60s} {c}", flush=True)
        del d
        torch.cuda.empty_cache()
