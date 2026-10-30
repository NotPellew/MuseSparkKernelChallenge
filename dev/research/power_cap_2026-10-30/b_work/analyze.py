"""Tables for b_energy_waste.md from the b_work JSON outputs (waitbench_out.json, moe_energy_out.json, moe_energy2_out.json).
Per arm and shape: median over the REP samples of J/call (idle-subtracted), us/call, total W, W above idle; spread = min..max;
paired deltas vs c1b within the same round (rep), median and range."""
import json
import os
import statistics as st
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def wb():
    d = json.load(open(os.path.join(HERE, "waitbench_out.json")))
    rows, G, W = d["rows"], d["grid"], d["nww"]
    print(f"## waitbench: {G} SMs x {W} waiting warps, idle {d['idle_W_med']:.2f} W [{min(d['idle_W_all']):.2f}, {max(d['idle_W_all']):.2f}]")
    print("| mode | W (med, min-max) | paired W over 'none' (med, min-max) | mW per waiting warp | SM MHz | T max C |")
    print("|---|---|---|---|---|---|")
    for m in ["none", "barsync", "trywait", "trywait_h", "trywait_ns", "testwait", "acq_hot", "acq_ns32", "acq_ns64", "smem_hot", "sleep1us", "fma"]:
        ws = [r["J"] / (r["t1"] - r["t0"]) for r in rows if r["mode"] == m]
        pd = []
        for rep in range(d["rep"]):
            a = [r["J"] / (r["t1"] - r["t0"]) for r in rows if r["mode"] == m and r["rep"] == rep]
            b = [r["J"] / (r["t1"] - r["t0"]) for r in rows if r["mode"] == "none" and r["rep"] == rep]
            pd.append(a[0] - b[0])
        sm = st.median(r["sm_MHz_med"] for r in rows if r["mode"] == m)
        T = max(r["temp_C_max"] for r in rows if r["mode"] == m)
        print(f"| {m} | {st.median(ws):.2f} ({min(ws):.2f}-{max(ws):.2f}) | {st.median(pd):+.2f} ({min(pd):+.2f}..{max(pd):+.2f}) | "
              f"{1000 * st.median(pd) / (G * W):.2f} | {sm:.0f} | {T} |")


def me(fname, ref="c1b"):
    p = os.path.join(HERE, fname)
    if not os.path.exists(p):
        return
    d = json.load(open(p))
    for case, row in d["cases"].items():
        s = row["samples"]
        pid = row["idle_W_med"]
        arms = list(row["energy"])
        print(f"\n## {fname} {case}: idle {pid:.1f} W [{min(row['idle_W_all']):.1f}, {max(row['idle_W_all']):.1f}]"
              + (f", weights {row['weight_MB']:.1f} MB/call" if "weight_MB" in row else "")
              + (f", cold-L2 us: {json.dumps({a: round(v, 1) for a, v in row['cold_us_med'].items()})}" if "cold_us_med" in row else ""))
        print("| arm | mJ/call (med, min-max) | us/call back-to-back | W total | W above idle | dJ/call vs c1b, paired (med, min..max) | "
              "dus/call vs c1b, paired | SM MHz | mem MHz | T max | SW cap frac |")
        print("|---|---|---|---|---|---|---|---|---|---|---|")
        for a in arms:
            e = row["energy"][a]
            ss = [x for x in s if x["arm"] == a]
            dj, du = [], []
            for rep in sorted({x["rep"] for x in ss}):
                xa = [x for x in ss if x["rep"] == rep]
                xr = [x for x in s if x["arm"] == ref and x["rep"] == rep]
                if xa and xr:
                    ja = (xa[0]["J"] - pid * xa[0]["t"]) / xa[0]["calls"]
                    jr = (xr[0]["J"] - pid * xr[0]["t"]) / xr[0]["calls"]
                    dj.append(1000 * (ja - jr))
                    du.append(1e6 * (xa[0]["t"] / xa[0]["calls"] - xr[0]["t"] / xr[0]["calls"]))
            mem = st.median(x["mem_MHz_med"] for x in ss)
            djs = f"{st.median(dj):+.3f} ({min(dj):+.3f}..{max(dj):+.3f})" if dj and a != ref else "-"
            dus = f"{st.median(du):+.2f} ({min(du):+.2f}..{max(du):+.2f})" if du and a != ref else "-"
            print(f"| {a} | {e['mJ_per_call_med']:.3f} ({e['mJ_per_call_min']:.3f}-{e['mJ_per_call_max']:.3f}) | {e['us_per_call_med']:.2f} "
                  f"({e['us_per_call_min']:.2f}-{e['us_per_call_max']:.2f}) | {e['W_total_med']:.1f} | {e['W_above_idle_med']:.1f} | {djs} | {dus} | "
                  f"{e['sm_MHz_med']:.0f} | {mem:.0f} | {e['temp_C_max']} | {e['swcap_frac_max']:.2f} |")
        if "vs_c1b" in row:
            print(f"outputs vs c1b: {json.dumps(row['vs_c1b'])}; c1b ref ok {row.get('c1b_ref_ok')}")
        if "stock_cfg" in row:
            print(f"stock-like tuned cfg: {row['stock_cfg']}")


def me2_pairs(fname="moe_energy2_out.json"):
    p = os.path.join(HERE, fname)
    if not os.path.exists(p):
        return
    d = json.load(open(p))
    print(f"\n## {fname}: paired deltas (B - A, same round), median (min..max) over rounds")
    print("| bs | B vs A | dmJ/call | dW total | dus/call | A mJ/call | B mJ/call | A W | B W |")
    print("|---|---|---|---|---|---|---|---|---|")
    for case, row in d["cases"].items():
        pid = row["idle_W_med"]
        s = row["samples"]
        for b, a in (("stream_h", "stream"), ("bw2", "c1b"), ("bw2+gemm", "c1b+gemm")):
            dj, dw, du = [], [], []
            for rep in sorted({x["rep"] for x in s}):
                xa = [x for x in s if x["arm"] == a and x["rep"] == rep]
                xb = [x for x in s if x["arm"] == b and x["rep"] == rep]
                if xa and xb:
                    xa, xb = xa[0], xb[0]
                    ja = (xa["J"] - pid * xa["t"]) / xa["calls"]
                    jb = (xb["J"] - pid * xb["t"]) / xb["calls"]
                    dj.append(1000 * (jb - ja)); dw.append(xb["J"] / xb["t"] - xa["J"] / xa["t"])
                    du.append(1e6 * (xb["t"] / xb["calls"] - xa["t"] / xa["calls"]))
            if not dj:
                continue
            ea, eb = row["energy"][a], row["energy"][b]
            print(f"| {case} | {b} vs {a} | {st.median(dj):+.3f} ({min(dj):+.3f}..{max(dj):+.3f}) | {st.median(dw):+.1f} ({min(dw):+.1f}..{max(dw):+.1f}) | "
                  f"{st.median(du):+.2f} ({min(du):+.2f}..{max(du):+.2f}) | {ea['mJ_per_call_med']:.3f} | {eb['mJ_per_call_med']:.3f} | {ea['W_total_med']:.1f} | {eb['W_total_med']:.1f} |")


if __name__ == "__main__":
    wb()
    me("moe_energy_out.json")
    me("moe_energy2_out.json")
    me2_pairs()
