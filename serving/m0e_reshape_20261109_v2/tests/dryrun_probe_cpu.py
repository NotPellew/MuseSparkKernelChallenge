#!/usr/bin/env python3
"""CPU dry run of box/m0e_probe.py's measurement plumbing (no GPU, no kernel): build_fast, the path record in production
order (scored by box/m0e_score.py's own path_problems), the planted block defects on both builds and the mixed-route
mutants (a rejected mutant must carry its witness), with a stand-in "kernel" that computes the FP32-accumulation model of
the reference. Proves the plumbing (indexing, records, doses, detection logic), not the kernel. item_meter and the warm
stage need CUDA and are not exercised here.   CUDA_VISIBLE_DEVICES= OKC_NOLOCK=1 OKC_MEM=12G dev/gpurun .venv/bin/python -I -B \
              serving/m0e_reshape_20261109_v2/tests/dryrun_probe_cpu.py --tree <M0e tree>"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fixtures_cpu as F  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", required=True)
    a = ap.parse_args()
    adm, rc = F.install_stubs(Path(a.tree))
    st, rn, bd = adm.selftest, adm.runner, adm.build
    sys.path.insert(0, str(HERE.parent / "box"))
    import m0e_probe as P  # noqa: E402
    import m0e_score as SC  # noqa: E402

    gl = P.load_pinned("gate_lib", next(p for p in P.PINS if p.name == "gate_lib.py"))
    gen = torch.Generator().manual_seed(21)
    layer = F.FakeLayer(gen, sc6=True)
    layer.gate_up_proj_weight_scale.data = torch.randint(0x30, 0x48, (32, 8192, 256), generator=gen, dtype=torch.uint8).view(torch.float8_e4m3fn)
    layer.down_proj_weight_scale.data = torch.randint(0x40, 0x48, (32, 4096, 256), generator=gen, dtype=torch.uint8).view(torch.float8_e4m3fn)
    layer.local_expert_offset = 64
    layer.gate_up_proj_weight_scale_2 = torch.full((32, 2), 2.0**-9)
    layer.down_proj_weight_scale_2 = torch.full((32,), 2.0**-9)
    eff = torch.full((4096,), 0.8125); eff[401] = 5.53125
    layer._modules["post_expert_norm"] = F.StubNorm(eff.to(torch.bfloat16))
    cuda_src = bd.cuda_source()

    class FakeExt:
        """Writes the FP32 model of the reference for whichever layer's natives the weight slots came from."""
        def __init__(self, defines):
            self.__name__ = bd.extension_name(tuple(defines), cuda_src, "90a")  # RESHAPE: no DQ7 define

        def wgs_moe_forward(self, weights, scratch, x, ids, tw, out, lo, nloc, grid):  # RESHAPE: 5-slot ABI
            src = BANK_OWNER[weights[0].data_ptr()]
            out.copy_(F.fp32_reference(st, layer=src, x=x, ids=ids, tw=tw, gs13=weights[1], gs2=weights[3],
                                       eff=1.0 + weights[4].double(), lo=lo))

    BANK_OWNER = {}
    orig_build = adm.packing.build_banks

    def build_banks(lay, *, sc6, on_expert=None):
        banks = orig_build(lay, sc6=sc6, on_expert=on_expert)
        BANK_OWNER[banks[0].data_ptr()] = lay
        return banks

    adm.packing.build_banks = build_banks
    bd.load_kernel = lambda d, deadline: FakeExt(d)
    rn.shared_state = lambda dev: {"scratch": [], "grid": 132, "no_lut": torch.empty(0, dtype=torch.int32)}
    t0 = time.time()
    fast, sc6 = P.build_fast(adm, layer)
    x, ids, tw = P.iso_inputs(adm, 64, "cpu")
    ref = st._reference(layer=layer, x=x, ids=ids, tw=tw, gs13=fast.w13_global_scale, gs2=fast.w2_global_scale, eff=1.0 + fast.norm_weight.double(),  # RESHAPE
                        lo=64, check_time=lambda s: None)
    path, outs = P.path_record(adm, fast, x, ids, tw)
    path_problems = SC.path_problems(path)
    rec = {"sc6": sc6, "path": path, "path_problems": path_problems, "clean": {b: {k: [max(v), min(v)] for k, v in P.block_rec(adm, o, ref).items()} for b, o in outs.items()}}
    rec["defects"] = [d for b in ("main",) for d in P.plant(adm, gl, layer, fast, b, x, ids, tw, ref, outs[b])]  # RESHAPE-V2: one build
    rec["mixed"] = P.mixed_rec(adm, fast, layer, 64, 256)
    rec["seconds"] = round(time.time() - t0, 1)
    ok = not path_problems and path["sequence"] == SC.SEQUENCE and len(rec["defects"]) == 5 and all(P.REQUIRED[d["defect"]] == d["stat"] for d in rec["defects"])
    bounds = {"main": st.MAIN_BLOCK_BOUNDS}  # RESHAPE-V2: one build
    caught = {f"{d['defect']}/{d['build']}": (abs(d[d["stat"]]) >= bounds[d["build"]][0 if d["stat"] == "bias" else 1]) for d in rec["defects"]}
    mixed_ok = all((rec["mixed"][m] is None and rec["mixed"].get(m + "_witness", "").startswith("AdmissionRejected"))
                   or (rec["mixed"][m] is not None and rec["mixed"][m] >= st.MIXED_BOUND) for m in P.MIXED_MUTANTS) \
        and rec["mixed"]["clean"] < st.MIXED_BOUND
    rec["caught_at_main_bounds"] = caught
    print(json.dumps(rec, indent=1, default=str)[:6000])
    verdict = ok and mixed_ok and all(caught.values())
    print(f"DRYRUN {'OK' if verdict else 'FAIL'}: path problems {path_problems}, defects {sum(caught.values())}/{len(caught)} caught, mixed {mixed_ok}")
    (HERE / "out/dryrun_probe_cpu.json").write_text(json.dumps(rec, indent=1, default=str) + "\n")
    return 0 if verdict else 1


if __name__ == "__main__":
    sys.exit(main())
