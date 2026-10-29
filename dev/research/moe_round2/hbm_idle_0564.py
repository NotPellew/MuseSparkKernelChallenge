#!/usr/bin/env python3
"""MoE round 2 (Opus #1, desk, KernelLab 29zm ask): how idle is HBM during the median CTA's A->B wait? From box 0564's
c1b stamps (holes/results/stx_c1b_0564.log: per-replay medians / maxima over CTAs only, NO per-CTA stamps, so the A-end
distribution is MODELED). bs8 / 16 clean; bs1 partly contaminated (TG debug stamps over the STX slots of CTAs 0..32).
ESTIMATE assumptions:
  - A-end (consumer a_done) times ~ normal over the 132 CTAs: sigma = (max - median) / 2.53 (E[max of 132 normals]).
  - a CTA keeps HBM demand until its last issued B unit lands, L = 1.0 or 1.5 us after its own a_done (the ring's 3rd B
    unit is issued at a_done).
  - per-CTA streaming rate when few CTAs stream: 110 GB/s (Little: 3 x 36 KB in flight / ~1 us unloaded latency) or
    70 GB/s (consumer-limited guess); HBM peak 3.8 TB/s (V3 stream, MEASURED 0637).
Window = [median a_done + L, median first_b] (the median CTA's own idle time); f(t) = share of CTAs still streaming;
u(t) = min(1, f * 132 * rate / peak); idle HBM-us = integral of (1 - u) over the window = the most HBM time C1 can fill free.
  python3 dev/research/moe_round2/hbm_idle_0564.py
"""
import json
import math
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
LOG = os.path.join(ROOT, "problems", "moe_w4a16", "holes", "results", "stx_c1b_0564.log")
EMAX132, PEAK, G = 2.53, 3.8, 132


def phi(z):
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


def main():
    print("bs seed | wait | sigma | per (L, rate GB/s): window, mean share still streaming, mean HBM util, idle HBM-us")
    for line in open(LOG):
        if "STX_CASE" not in line:
            continue
        c = json.loads(line.split("STX_CASE ", 1)[1])
        if c["bs"] > 16:
            continue
        med, mx, fb = c["a_done"], c["a_done_max"], c["first_b"]
        sig = (mx - med) / EMAX132
        out = [c["bs"], c["seedtag"], round(fb - med, 2), round(sig, 2)]
        for L in (1.0, 1.5):
            for rate in (110, 70):
                t0, t1 = med + L, fb
                if t1 <= t0:
                    out.append((L, rate, 0.0, None, None, 0.0))
                    continue
                n, fs, us = 400, 0.0, 0.0
                dt = (t1 - t0) / n
                for i in range(n):
                    t = t0 + (i + 0.5) * dt
                    f = 1 - phi((t - L - med) / sig)
                    fs += f * dt
                    us += min(1.0, f * G * rate / 1000 / PEAK) * dt
                W = t1 - t0
                out.append((L, rate, round(W, 2), round(fs / W, 2), round(us / W, 2), round(W - us, 2)))
        print(out)
    print(f"C1 prefetch: {G} x 3 x 36864 B = {G * 3 * 36864 / 1e6:.1f} MB = {G * 3 * 36864 / 1e6 / PEAK:.2f} us of HBM at peak")


if __name__ == "__main__":
    main()
