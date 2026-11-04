import sys, torch
sys.path.insert(0, "/work/serving/m0_20261103/box")
import m0_box as B
torch.backends.cuda.matmul.allow_tf32 = False
mods = {v: B.load_variant(v, stub=False) for v in ("m0b", "m0c")}
w = B.layer_weights("board")
norm = B.make_norm(w["post_norm_w"])
eff_bf16 = norm._get_effective_weight().detach().to(torch.bfloat16)
eff = 1.0 + mods["m0c"]._kernel_norm_weight(norm).float()
layer = B.make_layer(w, 96, norm)
gs13 = mods["m0c"]._stock_gate_global_scale(layer.gate_up_proj_weight_scale_2)
gs2 = mods["m0c"]._stock_down_global_scale(layer.down_proj_weight_scale_2)
for name, (x, ids, tw) in (("timing T1 (serving_input(1, 96, 4243))", B.serving_input(1, 96, 4243)),
                           ("self-test T1 (_synthetic(1, 256, 96, 4243))", mods["m0c"]._synthetic(1, 256, 96, 4243, "cuda"))):
    ob = mods["m0b"]._reference(layer, x, ids, tw, gs13, gs2, eff, 96)
    oc = mods["m0c"]._reference(layer, x, ids, tw, gs13, gs2, eff, 96)
    ref = B.ref_models(layer, eff_bf16, x, ids, tw, 96, torch.float64)
    local = int(((ids >= 96) & (ids < 128)).sum())
    print(f"{name}: local routes {local}; completed outputs below 2^-7: gate/up {ref['sub_share']['gemm1']:.2e}, down {ref['sub_share']['gemm2']:.2e}; "
          f"M0c oracle == M0b oracle bit share {B.bit_equal(oc, ob):.6f}; independent refs == module oracles: "
          f"{B.bit_equal(ref['stock_scale'], oc):.4f} / {B.bit_equal(ref['exact'], ob):.4f}")
