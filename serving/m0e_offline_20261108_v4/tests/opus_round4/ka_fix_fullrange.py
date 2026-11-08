"""Fix candidate that keeps full scale-byte coverage (CPU): v3 codes (positive gate) and v3 endpoints in block 255, but
NO upper-half move of the hot scale bytes; each token gets its own power-of-two one-hot magnitude 2^k, k in [-12, 24].
Counts tokens nonzero and detecting all 8 magnitude mutants, validates against the pinned reference, and lists the
hot byte values covered below 0x08 (LUT subnormals)."""
import pathlib, sys, json, torch
here = pathlib.Path(__file__).resolve().parent
sys.argv = [sys.argv[0], '--repo', sys.argv[1], '--out', '/dev/null']
g = {'__name__': 'h', '__file__': str(here/'ka_fix_feasibility.py')}
exec(compile((here/'ka_fix_feasibility.py').read_text().split('\nrows = []\nfor fam in FAM:')[0], 'feas', 'exec'), g)
B, FAM, Chain, synth, put_codes, code14 = g['B'], g['FAM'], g['Chain'], g['g']['synth'], g['g']['put_codes'], g['g']['code14']
def build(fam):
    s_lo, s_hi = FAM[fam]; L = synth(s_lo, s_hi)
    put_codes(L, lambda r: torch.where(r < 4096, 1 + r % 7, code14(r)))
    for sf in (L.gate_up_proj_weight_scale, L.down_proj_weight_scale):
        b = sf.view(torch.uint8); b[0, 0, 255] = s_lo; b[0, 1, 255] = s_hi
    return L
res = []
for fam in FAM:
    L = build(fam)
    for T in (32, 64):
        ch = Chain(L, T); best = torch.zeros(T, dtype=torch.long); score = torch.full((T,), -1)
        for k in range(24, -13, -1):
            base, m = g['mutants'](ch, torch.full((T,), 2.0 ** k, dtype=torch.float64))
            s = sum(v.long() for v in m.values()) * (base != 0).long(); take = s > score; best[take] = k; score[take] = s[take]
        xv = 2.0 ** best.double(); base, m = g['mutants'](ch, xv)
        x = torch.zeros((T, 4096), dtype=torch.bfloat16); x[torch.arange(T), ch.c] = xv.to(torch.bfloat16)
        ids = torch.full((T, 8), (L.local_expert_offset + 136) % 256, dtype=torch.int32); ids[:, 0] = L.local_expert_offset + torch.arange(T) % 32
        ref = B.ref_reference(L, L.eff, x, ids, torch.full((T, 8), 0.125), L.local_expert_offset, torch.float64, stock_first=True)
        full = torch.zeros((T, 4096), dtype=torch.bfloat16); full[torch.arange(T), ch.c] = base
        allm = sum(v.long() for v in m.values()).eq(len(m)) & (base != 0)
        r = dict(family=fam, T=T, replica_equals_pinned=bool(torch.equal(full.view(torch.int16), ref.view(torch.int16))),
                 nonzero_per_token=sorted(set((ref != 0).sum(1).tolist())), tokens_all_8=int(allm.sum()),
                 log2_x=sorted(set(best.tolist())), sub8_bytes_covered=dict(gate=sorted(set(ch.sg[allm & (ch.sg < 8)].tolist())),
                 up=sorted(set(ch.su[allm & (ch.su < 8)].tolist())), down=sorted(set(ch.sd[allm & (ch.sd < 8)].tolist()))),
                 min_hot_byte=dict(gate=int(ch.sg.min()), up=int(ch.su.min()), down=int(ch.sd.min())))
        res.append(r); print(json.dumps(r), flush=True)
    del L
json.dump(res, open(here/'ka_fix_fullrange.json', 'w'), indent=1)
