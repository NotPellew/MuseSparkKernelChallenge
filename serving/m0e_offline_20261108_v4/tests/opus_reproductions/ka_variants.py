"""Zero-known-answer token counts (stock_first independent reference) for: v1 codes, v2 codes, and candidate fixes.
Same replication as ka_sim.py; only the code assignment / hot-block scale bytes differ per variant."""
import importlib.util, json, sys, types, pathlib
import torch
repo = pathlib.Path(sys.argv[1])
spec = importlib.util.spec_from_file_location('m0_box', repo/'serving/m0_20261103/box/m0_box.py'); B = importlib.util.module_from_spec(spec); spec.loader.exec_module(B)
def v2code(row, m=1):
    c = 1 + (row * m) % 14; return c + (c >= 8)
VARIANTS = {
 'v1_sealed': dict(gu=lambda r: r % 16, dn=lambda j: (j * 7) % 16, hot=None),
 'v2_sealed': dict(gu=lambda r: v2code(r), dn=lambda j: v2code(j, 5), hot=None),
 'cand_pos_gate': dict(gu=lambda r: torch.where(r < 4096, 1 + r % 7, v2code(r)), dn=lambda j: v2code(j, 5), hot=None),
 'cand_pos_gate_upper_half_hot_scales': dict(gu=lambda r: torch.where(r < 4096, 1 + r % 7, v2code(r)), dn=lambda j: v2code(j, 5), hot='upper'),
}
def synthetic(s_lo, s_hi, seed=3, lo=64):
    gen = torch.Generator(device='cpu').manual_seed(seed)
    u8 = lambda *s: torch.randint(0, 256, s, generator=gen, dtype=torch.uint8)
    sc = lambda *s: torch.randint(s_lo, s_hi + 1, s, generator=gen, dtype=torch.uint8).view(torch.float8_e4m3fn)
    eff = (1.0 + (torch.randn(4096, generator=gen) * 0.05).to(torch.bfloat16).float()).to(torch.bfloat16)
    return types.SimpleNamespace(gate_up_proj=u8(32, 8192, 2048), gate_up_proj_weight_scale=sc(32, 8192, 256), down_proj=u8(32, 4096, 2048),
        down_proj_weight_scale=sc(32, 4096, 256), gate_up_proj_weight_scale_2=torch.tensor([[2.0**-9, 2.0**-8]] * 32),
        down_proj_weight_scale_2=torch.full((32,), 2.0**-9), local_expert_offset=lo), eff
res = {}
for vname, V in VARIANTS.items():
    tot = 0; n = 0; per = {}
    for fam, (s_lo, s_hi) in {'lut': (0x01, 0x3F), 'prmt': (0x08, 0x3F), 'prmt_sc6': (0x40, 0x7E)}.items():
        L, eff = synthetic(s_lo, s_hi)
        for sf in (L.gate_up_proj_weight_scale, L.down_proj_weight_scale):
            sf.view(torch.uint8).view(-1)[0] = s_lo; sf.view(torch.uint8).view(-1)[1] = s_hi
        lo = 64
        for t in (L.gate_up_proj, L.down_proj): t.zero_()
        rows = torch.arange(8192); k = rows % 4096
        L.gate_up_proj[:, rows, k // 2] = (V['gu'](rows) << (4 * (k % 2))).to(torch.uint8)
        j = torch.arange(4096); L.down_proj[:, j, j // 2] = (V['dn'](j) << (4 * (j % 2))).to(torch.uint8)
        if V['hot'] == 'upper':
            mid = (s_lo + s_hi + 1) // 2
            for T_ in (64,):
                cols = torch.arange(T_) * 61 % 4096
                for sf, rr in ((L.gate_up_proj_weight_scale, torch.cat((cols, 4096 + cols))), (L.down_proj_weight_scale, cols)):
                    b = sf.view(torch.uint8)
                    for r in rr.tolist():
                        c = r % 4096; v = b[:, r, c // 16]; b[:, r, c // 16] = torch.where(v < mid, v + (mid - s_lo), v)
            for sf in (L.gate_up_proj_weight_scale, L.down_proj_weight_scale):  # endpoints still forced (family selection unchanged)
                assert int(sf.view(torch.uint8).min()) == s_lo and int(sf.view(torch.uint8).max()) == s_hi
        for T in (32, 64):
            x = torch.zeros((T, 4096), dtype=torch.bfloat16); x[torch.arange(T), torch.arange(T) * 61 % 4096] = 256.0
            ids = torch.full((T, 8), (lo + 136) % 256, dtype=torch.int32); ids[:, 0] = lo + torch.arange(T) % 32
            tw = torch.full((T, 8), 0.125)
            ref = B.ref_reference(L, eff, x, ids, tw, lo, torch.float64, stock_first=True)
            z = [i for i in range(T) if int((ref[i] != 0).sum()) == 0]
            per[f'{fam}_T{T}'] = z; tot += len(z); n += T
    res[vname] = {'zero_known_answer_tokens': tot, 'token_cases': n, 'per_case': per}
print(json.dumps(res, indent=1))
