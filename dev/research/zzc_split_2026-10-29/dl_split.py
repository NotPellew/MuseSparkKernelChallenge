# zzb: how often does the decode layer's judge-like routing put > 64 tokens on one local expert (WGS split = extra weight read)?
# Uses the official reference.py (generate_weights / generate_input / ref_front / _router). Local 5070 Ti; RNG per seed differs
# from the H200 (KB infra), so read distributions, not individual seeds.
import sys, math, torch
sys.path.insert(0, 'problems/decode_layer')
import reference as R
torch.manual_seed(0)
dev = 'cuda'
W = R.generate_weights(R.WEIGHTS_SEED, device=dev)
NR = int(sys.argv[1]) if len(sys.argv) > 1 else 300
for batch in (16, 32):
    T = batch * 8
    for layer in ('sliding', 'full'):
      hs = []
      for s in range(3):
        d = R.generate_input(batch=batch, ctx=80000, layer=layer, seed=1000 + 17 * s + batch, q_len=8, spread='agentic', dist='soft', device=dev)
        with torch.no_grad():
            hs.append(R.ref_front(d, W)['h'])
        del d; torch.cuda.empty_cache()
      ext, routes, mx = [], [], []
      for h in hs:
        for i in range(NR):
            rt = R._router(torch.Generator(device=dev).manual_seed(77 + i * 0x9E3779B97F4A7C15 % (2**63 - 1)), dev, W['pre_ffn_norm'])
            ids = R.route(h, rt)[1].topk(R.TOP_K, dim=-1).indices
            rng = ids // R.LOCAL_EXPERTS
            pairs = torch.bincount(rng.flatten(), minlength=R.N_EXPERTS // R.LOCAL_EXPERTS)
            b = int(pairs.argmax())
            loc = ids[rng == b] - b * R.LOCAL_EXPERTS
            n = torch.bincount(loc, minlength=R.LOCAL_EXPERTS)
            e = int(((n + 63) // 64 - 1).clamp(min=0).sum())
            ext.append(e); routes.append(int(pairs.max())); mx.append(int(n.max()))
      ext_t = torch.tensor(ext, dtype=torch.float); r_t = torch.tensor(routes, dtype=torch.float)
      med = r_t.median()
      near = ext_t[(r_t / med - 1).abs() <= 0.05]
      print(f'T{T} {layer}: draws {len(ext)} | busiest routes median {med:.0f} | max tokens/expert median {sorted(mx)[len(mx)//2]} p90 {sorted(mx)[int(.9*len(mx))]} | '
            f'extra reads mean {ext_t.mean():.2f}, P(>=1) {(ext_t>=1).float().mean():.2f} | near-median-load draws {len(near)}: mean {near.mean():.2f}', flush=True)
