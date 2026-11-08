"""Feasibility of a minimal fix (CPU only): keep the v3 construction, but give each token's one-hot input its own
power-of-two magnitude 2^k (exact in BF16), chosen so the token's answer reacts to every magnitude mutant.
The chosen inputs are validated against the pinned m0_box.ref_reference bit for bit (replica) and for exactly one
nonzero element per token. This only shows that such a construction exists; it is not a proposed sealed design.
"""
import argparse, importlib.util, json, pathlib, sys
import torch

ap = argparse.ArgumentParser(); ap.add_argument('--repo', type=pathlib.Path, required=True); ap.add_argument('--out', type=pathlib.Path, required=True)
a = ap.parse_args(); torch.set_grad_enabled(False); torch.set_num_threads(6)
sys.argv = [sys.argv[0], '--repo', str(a.repo), '--out', '/dev/null']
here = pathlib.Path(__file__).resolve().parent
src = (here / 'ka_fast_sensitivity.py').read_text()
head = src.split('rows = []; xcheck = {}')[0]          # reuse the validated helpers only, not the main loop
g = {'__name__': 'helpers', '__file__': str(here / 'ka_fast_sensitivity.py')}
exec(compile(head, 'ka_fast_helpers', 'exec'), g)
B, build_v3, FAM, Chain, changed, neighbour, fp4, e4m3 = (g[n] for n in ('B', 'build_v3', 'FAM', 'Chain', 'changed', 'neighbour', 'fp4', 'e4m3'))


def answer_x(ch, xv, **kw):
    """Chain.answer with a per-token input magnitude xv (FP64 tensor of powers of two)."""
    sg = kw.get('sg', ch.sg); su = kw.get('su', ch.su); sd = kw.get('sd', ch.sd)
    cg = kw.get('cg', ch.cg); cu = kw.get('cu', ch.cu); cd = kw.get('cd', ch.cd)
    up_col = kw.get('up_col', 0); y_mult = kw.get('y_mult', 1.0)
    le = ch.le
    accg = xv * (fp4(cg) * e4m3(sg)); accu = xv * (fp4(cu) * e4m3(su))
    gate = B.ref_bf16(B.ref_stock_first(accg) * ch.gs13[le, 0]); up = B.ref_bf16(B.ref_stock_first(accu) * ch.gs13[le, up_col])
    act = B.ref_bf16(gate / (1.0 + torch.exp(-gate)) * up)
    y = B.ref_bf16(B.ref_stock_first(act * (fp4(cd) * e4m3(sd))) * ch.gs2[le]) * y_mult
    z = y * ch.eff; zn = z * torch.rsqrt(z.pow(2) / 4096.0 + 1e-8)
    return B.ref_bf16(torch.zeros_like(zn) + zn * 0.125).to(torch.bfloat16)


def mutants(ch, xv):
    base = answer_x(ch, xv)
    m = {'y_x2': answer_x(ch, xv, y_mult=2.0), 'up_global_col': answer_x(ch, xv, up_col=1),
         'gate_byte': answer_x(ch, xv, sg=neighbour(ch.sg)), 'up_byte': answer_x(ch, xv, su=neighbour(ch.su)),
         'down_byte': answer_x(ch, xv, sd=neighbour(ch.sd))}
    step = lambda cc: (cc & 8) | torch.where((cc & 7) < 7, (cc & 7) + 1, (cc & 7) - 1)
    m.update(gate_fp4=answer_x(ch, xv, cg=step(ch.cg)), up_fp4=answer_x(ch, xv, cu=step(ch.cu)), down_fp4=answer_x(ch, xv, cd=step(ch.cd)))
    return base, {k: changed(base, v) for k, v in m.items()}


rows = []
for fam in FAM:
    L = build_v3(fam)
    for T in (32, 64):
        ch = Chain(L, T)
        best = torch.full((T,), 8, dtype=torch.long); score = torch.full((T,), -1)
        for k in range(8, -30, -1):
            xv = torch.full((T,), 2.0 ** k, dtype=torch.float64)
            base, m = mutants(ch, xv)
            s = sum(v.long() for v in m.values()) * (base != 0).long()
            take = s > score
            best[take] = k; score[take] = s[take]
        xv = 2.0 ** best.double()
        base, m = mutants(ch, xv)
        # validate the chosen per-token inputs against the pinned reference
        x = torch.zeros((T, 4096), dtype=torch.bfloat16); x[torch.arange(T), ch.c] = xv.to(torch.bfloat16)
        assert torch.equal(x[torch.arange(T), ch.c].double(), xv)
        ids = torch.full((T, 8), (L.local_expert_offset + 136) % 256, dtype=torch.int32); ids[:, 0] = L.local_expert_offset + torch.arange(T) % 32
        tw = torch.full((T, 8), 0.125)
        ref = B.ref_reference(L, L.eff, x, ids, tw, L.local_expert_offset, torch.float64, stock_first=True)
        full = torch.zeros((T, 4096), dtype=torch.bfloat16); full[torch.arange(T), ch.c] = base
        exact = bool(torch.equal(full.view(torch.int16), ref.view(torch.int16)))
        rows.append(dict(family=fam, T=T, replica_equals_pinned_reference=exact, nonzero_per_token=sorted(set((ref != 0).sum(1).tolist())),
                         tokens_detecting_all_8_mutants=int(sum(v.long() for v in m.values()).eq(len(m)).sum()),
                         per_mutant_tokens={k: int(v.sum()) for k, v in m.items()}, chosen_log2_x=sorted(set(best.tolist()))))
        print(json.dumps(rows[-1]), flush=True)
    del L
a.out.write_text(json.dumps(dict(scope='CPU feasibility only', rows=rows), indent=1) + '\n')
