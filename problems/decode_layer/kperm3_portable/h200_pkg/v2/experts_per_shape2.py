#!/usr/bin/env python3
"""Reference-routing expert statistics per scored shape (candidate-independent; seeds 4242+i, J2 order).  Any GPU.
Writes per shape: T, local routes, distinct local experts AND the per-expert token counts (needed for dispatched/re-read accounting).
  python3 experts_per_shape2.py OUT.json"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "../../../../.."))
sys.path.insert(0, os.path.join(ROOT, "problems/decode_layer"))
import torch  # noqa: E402
import local_check as lc  # noqa: E402
import reference  # noqa: E402

weights = reference.generate_weights(reference.WEIGHTS_SEED)
out = {"label": "reference routing; a candidate may differ at near ties within the routing check tolerance (CLAIMED equal)", "shapes": {}}
for i, text in enumerate(lc.SCORED):
    case = lc.parse_case(text, 4242 + i)
    fields = reference.case_fields(case, weights)
    data = reference.generate_input(**{**case, **fields})
    ids = reference.ref_front(data, weights)["biased"].topk(reference.TOP_K, dim=-1).indices
    ls = fields["local_start"]
    loc = ids[(ids - ls) % reference.N_EXPERTS < reference.LOCAL_EXPERTS]
    counts = torch.bincount((loc - ls) % reference.N_EXPERTS, minlength=reference.LOCAL_EXPERTS).tolist()
    out["shapes"][text] = {"i": i, "T": int(ids.shape[0]), "local_routes": int(loc.numel()), "distinct_local_experts": int((torch.tensor(counts) > 0).sum()),
                           "per_expert_tokens": counts}
    print(f"shape{i} T={ids.shape[0]} routes={loc.numel()} distinct={out['shapes'][text]['distinct_local_experts']}", flush=True)
    torch.cuda.empty_cache()
with open(sys.argv[1], "x") as f:
    json.dump(out, f, indent=1)
