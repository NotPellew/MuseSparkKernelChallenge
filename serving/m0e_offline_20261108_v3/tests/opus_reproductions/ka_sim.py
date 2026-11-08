"""CPU replication of qualify_offline.check_decode_ka's construction (same CPU generator draws as synthetic_layer, same
forced endpoints, same ka_code assignment, same x/ids/tw), fed to the packet's pinned independent reference
m0_box.ref_reference(..., float64, stock_first=True). Counts per token: products per GEMM output and nonzero outputs.
No GPU, no kernel: this measures what the known answers ARE, not what the kernel returns."""
import importlib.util, json, sys, types, pathlib, ast
import torch
repo = pathlib.Path(sys.argv[1]); pk = repo/'serving/m0e_offline_20261108_v2'
spec = importlib.util.spec_from_file_location('m0_box', repo/'serving/m0_20261103/box/m0_box.py'); B = importlib.util.module_from_spec(spec); spec.loader.exec_module(B)
# ka_code taken verbatim from the sealed producer source (AST), not retyped
src = (pk/'qualify_offline.py').read_text(); tree = ast.parse(src)
ns = {}; exec(compile(ast.Module(body=[n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'ka_code'], type_ignores=[]), 'q', 'exec'), ns)
ka_code = ns['ka_code']
GS_GATE, GS_UP = 2.0**-9, 2.0**-8
def synthetic(scale_lo, scale_hi, seed=3, lo=64):
    gen = torch.Generator(device='cpu').manual_seed(seed)
    u8 = lambda *s: torch.randint(0, 256, s, generator=gen, dtype=torch.uint8)
    sc = lambda *s: torch.randint(scale_lo, scale_hi + 1, s, generator=gen, dtype=torch.uint8).view(torch.float8_e4m3fn)
    eff = (1.0 + (torch.randn(4096, generator=gen) * 0.05).to(torch.bfloat16).float()).to(torch.bfloat16)
    L = types.SimpleNamespace(gate_up_proj=u8(32, 8192, 2048), gate_up_proj_weight_scale=sc(32, 8192, 256), down_proj=u8(32, 4096, 2048),
        down_proj_weight_scale=sc(32, 4096, 256), gate_up_proj_weight_scale_2=torch.tensor([[GS_GATE, GS_UP]] * 32),
        down_proj_weight_scale_2=torch.full((32,), 2.0**-9), local_expert_offset=lo)
    return L, eff
out = {}
for fam, (s_lo, s_hi) in {'lut': (0x01, 0x3F), 'prmt': (0x08, 0x3F), 'prmt_sc6': (0x40, 0x7E)}.items():
    L, eff = synthetic(s_lo, s_hi)
    for sf in (L.gate_up_proj_weight_scale, L.down_proj_weight_scale):
        sf.view(torch.uint8).view(-1)[0] = s_lo; sf.view(torch.uint8).view(-1)[1] = s_hi
    lo = L.local_expert_offset
    for t in (L.gate_up_proj, L.down_proj): t.zero_()
    rows = torch.arange(8192); k = rows % 4096
    L.gate_up_proj[:, rows, k // 2] = (ka_code(rows) << (4 * (k % 2))).to(torch.uint8)
    j = torch.arange(4096)
    L.down_proj[:, j, j // 2] = (ka_code(j, 5) << (4 * (j % 2))).to(torch.uint8)
    for T in (32, 64):
        x = torch.zeros((T, 4096), dtype=torch.bfloat16); x[torch.arange(T), torch.arange(T) * 61 % 4096] = 256.0
        ids = torch.full((T, 8), (lo + 136) % 256, dtype=torch.int32); ids[:, 0] = lo + torch.arange(T) % 32
        tw = torch.full((T, 8), 0.125)
        ref = B.ref_reference(L, eff, x, ids, tw, lo, torch.float64, stock_first=True)
        exact = B.ref_reference(L, eff, x, ids, tw, lo, torch.float64, stock_first=False)
        nz_tok = (ref != 0).sum(1); nz_exact = (exact != 0).sum(1)
        # products per output element: count of k with x[k]!=0 and W[r,k]!=0
        prods1 = []; prods2 = []; acc2 = []
        for i in range(T):
            le = int(ids[i, 0]) - lo
            W1 = B.ref_dequant(L.gate_up_proj[le], L.gate_up_proj_weight_scale[le], torch.float64)
            p1 = ((x[i].double() != 0).double() @ (W1 != 0).double().T)
            W2 = B.ref_dequant(L.down_proj[le], L.down_proj_weight_scale[le], torch.float64)
            gs13, gs2 = B.ref_global_scales(L)
            a1 = x[i].double() @ W1.T
            h = B.ref_bf16(B.ref_stock_first(a1) * gs13[le])
            a = B.ref_bf16(h[:4096] / (1 + torch.exp(-h[:4096])) * h[4096:])
            p2 = ((a != 0).double() @ (W2 != 0).double().T)
            c = int(x[i].float().nonzero()[0, 0])
            prods1.append([int(p1.max()), int(p1[c]), int(p1[4096 + c])]); prods2.append([int(p2.max()), int(p2[c])])
            acc2.append(float((a @ W2.T)[c]))
        zero_tokens = [i for i in range(T) if int(nz_tok[i]) == 0]
        out[f'{fam}_T{T}'] = {'nonzero_elements_total': int((ref != 0).sum()), 'tokens': T,
            'tokens_with_zero_known_answer_stock_first': zero_tokens, 'n_zero_tokens': len(zero_tokens),
            'tokens_with_zero_exact_first': [i for i in range(T) if int(nz_exact[i]) == 0],
            'max_nonzero_per_token': int(nz_tok.max()),
            'gemm1_max_products_per_output': max(p[0] for p in prods1), 'gemm1_gate_up_products_at_hot_column_min': min(min(p[1], p[2]) for p in prods1),
            'gemm2_max_products_per_output': max(p[0] for p in prods2),
            'gemm2_acc_abs_at_hot_column_for_zero_tokens': [acc2[i] for i in zero_tokens][:8],
            'scorer_aggregate_gate_nonzero_elements_gt_0': int((ref != 0).sum()) > 0}
print(json.dumps(out, indent=1))
