#!/usr/bin/env python3
"""Judge-image smoke on the local sm_120 card (no c1b kernels: those are box-only on the WGS build).

  docker run --rm --gpus all --memory=10g -e PYTHONPATH=/work/serving/sglang/python -v $PWD:/work -w /work \
      lmsysorg/sglang:dev-muse-spark-open python3 serving/rehearsal_2026-10-30/image_smoke.py
Checks the parts port_check.py --h200 relies on, with the image's own deps: the real norm class through _check_layer
and _kernel_norm_weight, and stock Marlin's prepare + _marlin_expert_outputs + finalize on a stand-in layer (if the
image's Marlin kernels carry sm_120 code; otherwise it says so). Prints IMAGE_SMOKE OK|BAD.
"""
import os
import sys

sys.argv.append("--h200")  # port_check's box mode: real imports from the patched tree
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch  # noqa: E402
import port_check as pc  # noqa: E402

port = pc.load_port()
w = pc.layer_weights()
norm = pc.make_norm(w["post_norm_w"])
nw = port._kernel_norm_weight(norm)
print("norm class", type(norm).__name__, "eff dtype", norm._get_effective_weight().dtype, "exact gain", nw is not None)
real_cap = torch.cuda.get_device_capability
torch.cuda.get_device_capability = lambda *a, **k: (9, 0)
r = port._check_layer(pc.StandInLayer(w, 0, 256, norm), 16)
torch.cuda.get_device_capability = real_cap
print("_check_layer(good) ->", repr(r))
bad = int(r is not None) + int(nw is None)
r2 = port.prepare_layer(pc.StandInLayer(w, 0, 256, norm), group_size=16)  # real capability: must refuse, not raise
print("prepare_layer on sm_120 ->", r2)
bad += r2 is not None
try:
    stock = pc.marlin_stock({k: v.clone() for k, v in w.items()}, norm._get_effective_weight().to(torch.bfloat16), 0, 256)
    d = pc.reference.generate_input(8, "ep8", seed=508, dist="normal", device="cuda")
    y = stock(d["hidden_states"], d["topk_ids"].to(torch.int32), d["topk_weights"])
    torch.cuda.synchronize()
    ref = port._reference(pc.StandInLayer(w, 0, 256, norm), d["hidden_states"], d["topk_ids"].to(torch.int32),
                          d["topk_weights"], port._stock_gate_global_scale(w["w13_gs2"]),
                          w["w2_gs"].to(torch.bfloat16).float(), 1.0 + nw.float(), 0)
    print(f"stock Marlin T=8 on sm_120: shape {tuple(y.shape)} rel vs FP32 reference {pc.rel(y, ref):.3e}")
except Exception as exc:  # noqa: BLE001
    print(f"stock Marlin on sm_120 not runnable here: {type(exc).__name__}: {str(exc)[:300]}")
print("IMAGE_SMOKE", "OK" if bad == 0 else f"BAD {bad}")
