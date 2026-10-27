# kl_probe: computed feed numbers for the r19 DEFAULTS configs on H200 (132 SMs): tasks, tasks per CTA, tail, bytes in flight
import math
SM, HBM, LAT_NS = 132, 4.8e12, 800          # spec HBM; loaded DRAM latency assumption ~0.8 us
STREAM = 3.6e12                              # measured(okc job) flat stream of touched experts' codes (LABSTREAM, minus empty launch)
CFG = {  # bucket: (K1 (nw,ks,rb,nt8,cps), K2 (...)), distinct local experts D (computed, busiest rank)
    1: ((8, 8, 2, 1, 2), (8, 4, 1, 1, 3), 2.6),
    8: ((8, 2, 2, 1, 2), (8, 4, 2, 1, 2), 8.4),
    32: ((8, 2, 2, 2, 2), (8, 2, 2, 2, 2), 16.0)}
RB_BYTES = 16 * 4096 * 0.5625               # one 16-row block of one expert: 36 KB (32 KB codes + 4 KB scales)
print(f"Little's law: {HBM/1e12:.1f} TB/s x {LAT_NS} ns = {HBM*LAT_NS*1e-9/1e6:.2f} MB chip-wide = {HBM*LAT_NS*1e-9/SM/1e3:.1f} KB/SM"
      f"  (at the {STREAM/1e12:.1f} TB/s stream ceiling: {STREAM*LAT_NS*1e-9/SM/1e3:.1f} KB/SM)")
for bs, (k1, k2, D) in CFG.items():
    for name, (nw, ks, rb, nt8, cps), nrb in (("K1", k1, 512), ("K2", k2, 256)):
        rbg, nss = nw // ks, 16 // ks
        nrbg = nrb // (rbg * rb)
        T = round(D) * nrbg if bs > 1 else D * nrbg
        G = SM * cps
        per = T / G
        mx = math.ceil(per)
        task_kb = rbg * rb * RB_BYTES / 1e3
        infl_cta = nw * 1 * rb * 2304 / 1e3        # DSS = 1 register ring: one stage of RB row blocks per warp
        infl_sm = infl_cta * cps
        mb = D * nrb * RB_BYTES / 1e6
        rounds = mb * 1e6 / SM / (infl_sm * 1e3)
        print(f"bs{bs:<3}{name} nw{nw} ks{ks} rb{rb} nt8 {nt8}: task {rbg*rb} rb = {task_kb:6.1f} KB, {nss} super-steps/warp/task, "
              f"tasks T={T:6.0f} on G={G} CTAs -> {per:4.2f}/CTA (max {mx}, tail x{mx/per if per else 0:4.2f}); "
              f"in flight {infl_cta:4.1f} KB/CTA {infl_sm:5.1f} KB/SM; weights {mb:6.1f} MB = {rounds:4.1f} in-flight rounds/SM; "
              f"t@4.8 {mb/4.8:5.1f} us t@3.6 {mb/3.6:5.1f} us")
