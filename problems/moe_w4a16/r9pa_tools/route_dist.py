import sys, torch, statistics as st, math
sys.path.insert(0, "/home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/moe_w4a16")
import reference as R
dev = "cuda" if torch.cuda.is_available() else "cpu"
NS = 40
for bs in (1, 8, 16, 32, 128, 256):
    acc = {}
    hist = []
    for seed in range(NS):
        d = R.generate_input(bs, "ep8", seed=5000 + seed, device=dev)
        ids = d["topk_ids"].long().flatten()
        loc = ids[ids < 32]
        cnt = torch.bincount(loc, minlength=32)
        act = sorted([int(c) for c in cnt if c > 0], reverse=True)
        hist.append(act)
        def add(k, v): acc.setdefault(k, []).append(v)
        add("pairs", sum(act)); add("E", len(act)); add("max", act[0])
        add("top1share", act[0] / sum(act)); add("top4share", sum(act[:4]) / sum(act))
        for w in (8, 16, 32, 64, 128):
            add(f"tiles{w}", sum(math.ceil(c / w) for c in act))
            # padded token columns, i.e. MMA work in n8 units at tile width w
            add(f"n8_{w}", sum(math.ceil(c / w) * (w // 8) for c in act))
        add("n8_exact", sum(math.ceil(c / 8) for c in act))
        # experts with > 8 / > 16 / > 32 tokens
        for th in (8, 16, 32, 64):
            add(f"gt{th}", sum(1 for c in act if c > th))
    m = {k: st.mean(v) for k, v in acc.items()}
    print(f"bs{bs}: pairs {m['pairs']:.1f} E {m['E']:.2f} max {m['max']:.1f} top1 {m['top1share']:.2f} top4 {m['top4share']:.2f} | "
          + " ".join(f"tiles{w} {m[f'tiles{w}']:.1f}" for w in (8,16,32,64,128))
          + f" | n8 exact(ceil8) {m['n8_exact']:.1f} n8@16 {m['n8_16']:.1f} n8@32 {m['n8_32']:.1f} n8@64 {m['n8_64']:.1f}"
          + " | " + " ".join(f">{th}: {m[f'gt{th}']:.1f}" for th in (8,16,32,64)))
    print("   example sorted counts:", hist[0][:16], "...", hist[1][:12])
