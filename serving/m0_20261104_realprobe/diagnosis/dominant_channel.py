import importlib.util, sys, types, json, collections
from pathlib import Path
import torch
D = Path("/home/yannic/Documents/Repos/MuseSparkKernelChallenge/serving/m0_20261104_realprobe/diagnosis")
spec = importlib.util.spec_from_file_location("emulate_cpu", D / "emulate_cpu.py"); E = importlib.util.module_from_spec(spec); sys.modules["emulate_cpu"] = E; spec.loader.exec_module(E)
M = E.M; W = Path(sys.argv[1]); out = {}
for L, r in ((1, 0), (59, 6)):
    lo = 32 * r; ld = lambda s: E.load(W, s)
    layer = types.SimpleNamespace(gate_up_proj=ld(f"L{L}.r{r}.gate_up_proj"), gate_up_proj_weight_scale=ld(f"L{L}.r{r}.gate_up_proj_weight_scale"), down_proj=ld(f"L{L}.r{r}.down_proj"), down_proj_weight_scale=ld(f"L{L}.r{r}.down_proj_weight_scale"))
    eff = (ld(f"L{L}.post_expert_norm.weight") + 1.0).to(torch.bfloat16).float()
    gs13 = M._stock_gate_global_scale(ld(f"L{L}.gate_up_proj_weight_scale_2")[lo:lo + 32]); gs2 = M._stock_down_global_scale(ld(f"L{L}.down_proj_weight_scale_2")[lo:lo + 32])
    x, ids, tw = M._isolation(128, 256, lo, 7128, "cpu")
    # one expert's pre-gain GEMM2 output y (BF16) and post-norm z for each iso row: where does the energy sit?
    shares_y, shares_z, dom = [], [], collections.Counter()
    for i in range(0, 128, 4):
        le = i // 4
        y = M._oracle_gemm(M._bf16(torch.nn.functional.silu(M._oracle_gemm(x[i:i+1].double(), layer.gate_up_proj[le], layer.gate_up_proj_weight_scale[le], gs13[le])[:, :4096]) * M._oracle_gemm(x[i:i+1].double(), layer.gate_up_proj[le], layer.gate_up_proj_weight_scale[le], gs13[le])[:, 4096:]), layer.down_proj[le], layer.down_proj_weight_scale[le], gs2[le])
        z = y * eff.double()
        shares_y.append(float(y.max().abs() ** 0 * (y.pow(2).max() / y.pow(2).sum())))
        shares_z.append(float(z.pow(2).max() / z.pow(2).sum()))
        dom[int(z.abs().argmax())] += 1
    out[f"L{L}r{r}"] = {"eff_argmax": int(eff.argmax()), "eff_max": float(eff.max()), "dominant_channel_counts": dom.most_common(3),
                        "y_share_median": sorted(shares_y)[16], "z_share_median": sorted(shares_z)[16]}
print(json.dumps(out, indent=1))
