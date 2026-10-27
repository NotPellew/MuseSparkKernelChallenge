# simulate the judge's router-seed choice: routers whose busiest-GPU load matches router_load targets, print counts
import sys, torch, math
sys.path.insert(0, '/home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/prefill_layer')
import reference as R
dev = "cuda"
w = R.generate_weights(R.WEIGHTS_SEED)
targets = {753: 1400, 3012: 5710}
hs = {}
for B, T in ((1, 753), (4, 3012)):
    d = R.generate_input(batch=B, ctx=4096, layer="sliding", seed=7 + T, q_len=753, spread="agentic" if B > 1 else "fixed")
    d["local_start"] = torch.zeros((), dtype=torch.int32, device=dev) if not isinstance(d.get("local_start"), torch.Tensor) else d["local_start"]
    hs[T] = R.ref_front(d, w)["h"].double()
    del d
    torch.cuda.empty_cache()
found = {753: [], 3012: []}
for i in range(1, 3000):
    g = torch.Generator(device=dev).manual_seed(1000003 * i + 17)
    r = R._router(g, dev, None)
    ok = True
    res = {}
    for T, h in hs.items():
        sc = torch.sigmoid((h @ r["router"].double().T) * R.ROUTER_MULTIPLIER).float() + r["router_bias"]
        ids = sc.topk(8, -1).indices
        pairs = torch.bincount((ids // 32).flatten(), minlength=8)
        b = int(pairs.argmax())
        loc = ids[(ids >= 32 * b) & (ids < 32 * b + 32)] - 32 * b
        c = sorted(torch.bincount(loc, minlength=32).tolist(), reverse=True)
        res[T] = c
        if abs(sum(c) / targets[T] - 1) > 0.03:
            ok = False
    if ok:
        for T in hs:
            found[T].append(res[T])
        print(f"seed#{i}: " + " | ".join(f"T={T} routes {sum(c)} touched {sum(1 for x in c if x)} {c[:16]}" for T, c in res.items()), flush=True)
        if len(found[753]) >= 6:
            break
