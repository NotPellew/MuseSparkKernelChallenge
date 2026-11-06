#!/usr/bin/env python3
"""Stage 3 replacement check (AGENTS.md "No H200"), M0e v2, real slices, CPU. An FP32 model stands in for the kernel.
Derivation items only (L1.r0, L31.r3, L59.r2, L59.r6). Records statistics only, never a weight or scale value."""
import argparse, json, sys, time
from pathlib import Path
import torch

V2 = Path(sys.argv[1]).resolve(); sys.argv.pop(1)
sys.path.insert(0, str(V2 / "tests")); sys.path.insert(0, str(V2 / "box"))
import fixtures_cpu as F

ap = argparse.ArgumentParser()
ap.add_argument("--tree", required=True); ap.add_argument("--scratch", required=True); ap.add_argument("--plan", required=True)
ap.add_argument("--out", required=True); ap.add_argument("--items", default="L1.r0,L59.r6,L31.r3,L59.r2")
a = ap.parse_args()
adm, rc = F.install_stubs(Path(a.tree))
import m0e_probe as P, m0e_score as SC
st, rn, bd = adm.selftest, adm.runner, adm.build
gl = P.load_pinned("gate_lib", next(p for p in P.PINS if p.name == "gate_lib.py"))
items = {i["id"]: i for i in json.load(open(a.plan))["items"]}
DT = {"U8": torch.uint8, "F8_E4M3": torch.float8_e4m3fn, "F32": torch.float32, "BF16": torch.bfloat16}

def load(iid):
    it = items[iid]; n = it["end"] - it["start"]; p = Path(a.scratch) / f"{iid}.bin"
    assert p.stat().st_size == n, iid
    return torch.from_file(str(p), shared=False, size=n, dtype=torch.uint8).view(DT[it["dtype"]]).reshape(it["shape"])

class RealLayer(torch.nn.Module):
    num_marlin_layers = 0
    def __init__(self, L, r):
        super().__init__()
        for s in ("gate_up_proj", "gate_up_proj_weight_scale", "down_proj", "down_proj_weight_scale"):
            setattr(self, s, torch.nn.Parameter(load(f"L{L}.r{r}.{s}"), requires_grad=False))
        lo = 32 * r
        self.local_expert_offset = lo
        self.gate_up_proj_weight_scale_2 = load(f"L{L}.gate_up_proj_weight_scale_2")[lo:lo + 32].contiguous()
        self.down_proj_weight_scale_2 = load(f"L{L}.down_proj_weight_scale_2")[lo:lo + 32].contiguous()
        w = load(f"L{L}.post_expert_norm.weight")
        self._modules["post_expert_norm"] = F.StubNorm((w.float() + 1.0).to(torch.bfloat16))

cuda_src = bd.cuda_source(); OWNER = {}
class FakeExt:
    def __init__(self, d): self.__name__ = bd.extension_name(bd._with_dq7(d), cuda_src, "90a")
    def okc_run(self, weights, scratch, x, ids, tw, out, lo, nloc, grid):
        out.copy_(F.fp32_reference(st, layer=OWNER[weights[0].data_ptr()], x=x, ids=ids, tw=tw, gs13=weights[2], gs2=weights[5], eff=1.0 + weights[7].double(), lo=lo))
orig = adm.packing.build_banks
def build_banks(lay, *, sc6, on_expert=None):
    b = orig(lay, sc6=sc6, on_expert=on_expert); OWNER[b[0].data_ptr()] = lay; return b
adm.packing.build_banks = build_banks
bd.load_kernel = lambda d, deadline: FakeExt(d)
rn.shared_state = lambda dev: {"scratch": [], "grid": 132, "no_lut": torch.empty(0, dtype=torch.int32)}

(b_main, e_main) = st.MAIN_BLOCK_BOUNDS
out = {"bounds_main": [b_main, e_main], "mixed_bound": st.MIXED_BOUND, "items": {}}
for tag in a.items.split(","):
    L, r = int(tag.split(".")[0][1:]), int(tag.split(".")[1][1:]); lo = 32 * r; t0 = time.time()
    layer = RealLayer(L, r)
    rej = adm.check_layer.__wrapped__(layer) if hasattr(adm.check_layer, "__wrapped__") else None
    fast, sc6 = P.build_fast(adm, layer)
    x, ids, tw = P.iso_inputs(adm, lo, "cpu")
    ref = st._reference(layer=layer, x=x, ids=ids, tw=tw, gs13=fast.weights[2], gs2=fast.weights[5], eff=1.0 + fast.weights[7].double(), lo=lo, check_time=lambda s: None)
    path, outs = P.path_record(adm, fast, x, ids, tw)
    clean = {b: P.block_rec(adm, o, ref) for b, o in outs.items()}
    summary = {b: {"max_abs_bias": max(abs(v) for v in c["bias"]), "max_excess": max(c["excess"])} for b, c in clean.items()}
    defects = [d for b in ("main", "small") for d in P.plant(adm, gl, layer, fast, b, x, ids, tw, ref, outs[b])]
    mixed = P.mixed_rec(adm, fast, layer, lo, 256)
    caught = {f"{d['defect']}/{d['build']}": {"stat": d["stat"], "value": d[d["stat"]], "caught": abs(d[d["stat"]]) >= (b_main if d["stat"] == "bias" else e_main)} for d in defects}
    clean_ok = all(s["max_abs_bias"] < b_main and s["max_excess"] < e_main for s in summary.values())
    mixed_ok = mixed["clean"] < st.MIXED_BOUND and all((mixed[m] is None and str(mixed.get(m + "_witness", "")).startswith("AdmissionRejected")) or (mixed[m] is not None and mixed[m] >= st.MIXED_BOUND) for m in P.MIXED_MUTANTS)
    rec = {"sc6": sc6, "path_problems": SC.path_problems(path), "clean": summary, "clean_ok": clean_ok, "defects": caught, "defects_caught": sum(v["caught"] for v in caught.values()), "defects_total": len(caught),
           "mixed": {k: v for k, v in mixed.items() if not k.endswith("_witness")}, "mixed_ok": mixed_ok, "seconds": round(time.time() - t0, 1)}
    out["items"][tag] = rec
    print(tag, json.dumps({k: rec[k] for k in ("sc6", "clean", "clean_ok", "defects_caught", "defects_total", "mixed_ok", "path_problems", "seconds")}), flush=True)
    Path(a.out).write_text(json.dumps(out, indent=1, default=str) + "\n")
    del layer, fast, x, ids, tw, ref, outs; OWNER.clear()
ok = all(r["clean_ok"] and r["mixed_ok"] and r["defects_caught"] == r["defects_total"] and not r["path_problems"] for r in out["items"].values())
print("CPU_REPLACEMENT_CHECK", "PASS" if ok else "FAIL", f"{len(out['items'])} items"); sys.exit(0 if ok else 1)
