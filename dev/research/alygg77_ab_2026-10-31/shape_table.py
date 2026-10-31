"""Per-shape three-way table from judge JSON: vjeux base (76f9e776), stack10 (b51f1ab5), alygg77 (a61afb96).
All numbers copied by this script from the files named below; nothing typed by hand.
usage: python3 dev/research/alygg77_ab_2026-10-31/shape_table.py"""
import json, math
D = "problems/decode_layer/"
VJ = D + "rebase/profiles/cand_vj_base.76f9e7766dcf469c.json"
S10 = D + "stack/stack10/profiles/cand_stack10.b51f1ab584ea41e1.json"
AL = D + "ext/alygg77/results.json"

def key(c):
    return f"{c['load'].split()[0][0]}{c['load'].split()[1]}{c['layer'][0]}"

def judge(path):
    out = {}
    for b in json.load(open(path))["benchmarks"]:
        c = b["case"]
        out[key(c)] = dict(sg=b["baseline_ns"] / 1e3, us=b["median_ns"] / 1e3, sp=b["speedup"],
                           sol=b["speed_of_light_ns"] / 1e3, w=c["weight"], err=b["err_ns"] / 1e3)
    return out

def alygg(path):
    d = json.load(open(path))
    dec = [x for x in (d if isinstance(d, list) else d.get("results", d.get("problems", [])))
           if isinstance(x, dict) and x.get("kernel_file", "").endswith("muse_decode_layer.py")]
    if not dec:  # walk
        def walk(o):
            if isinstance(o, dict):
                if o.get("kernel_file", "").endswith("muse_decode_layer.py"):
                    yield o
                for v in o.values():
                    yield from walk(v)
            elif isinstance(o, list):
                for v in o:
                    yield from walk(v)
        dec = list(walk(d))
    r = dec[0]
    return {key(s["case"]): dict(sg=s["baseline_us"], us=s["ours_us"], sp=s["speedup"], w=s["case"]["weight"])
            for s in r["shapes"]}, r["job"]

vj, s10 = judge(VJ), judge(S10)
al, job = alygg(AL)
order = ["d1s", "d1f", "d16s", "d16f", "d32s", "d32f", "v1s", "v1f", "v16s", "v16f", "v32s", "v32f"]
print(f"alygg77 job {job}")
print("| shape | w | SOL µs | vj base µs (x) | stack10 µs (x) ±err | alygg77 µs (x) | alygg/s10 speedup | Δµs at s10's SGLang | log-weight share of gap |")
print("|---|---|---|---|---|---|---|---|---|")
tot = sum(math.log(al[k]["sp"] / s10[k]["sp"]) * s10[k]["w"] for k in order)
for k in order:
    a, s, v = al[k], s10[k], vj[k]
    r = a["sp"] / s["sp"]
    dus = s["sg"] / a["sp"] - s["us"]  # alygg's speedup applied to our run's SGLang time, minus our time
    sh = math.log(r) * s["w"] / tot
    print(f"| {k} | {s['w']} | {s['sol']:.1f} | {v['us']:.1f} ({v['sp']:.3f}) | {s['us']:.1f} ({s['sp']:.3f}) ±{s['err']:.1f} | "
          f"{a['us']:.1f} ({a['sp']:.3f}) | {r:.3f} | {dus:+.1f} | {100*sh:.0f}% |")
LOADS = ["d1", "d16", "d32", "v1", "v16", "v32"]
def load_sp(t, l):  # TASK.md:52: load time = sum of shape time x weight; speedup = SGLang load time / ours
    return (46 * t[l + "s"]["sg"] + 16 * t[l + "f"]["sg"]) / (46 * t[l + "s"]["us"] + 16 * t[l + "f"]["us"])
def board(t):  # geomean over loads
    return math.exp(sum(math.log(load_sp(t, l)) for l in LOADS) / 6)
print()
print("| load | vj base | stack10 | alygg77 | alygg/s10 | share of board gap |")
print("|---|---|---|---|---|---|")
gap = sum(math.log(load_sp(al, l) / load_sp(s10, l)) for l in LOADS)
for l in LOADS:
    r = load_sp(al, l) / load_sp(s10, l)
    print(f"| {l} | {load_sp(vj, l):.3f} | {load_sp(s10, l):.3f} | {load_sp(al, l):.3f} | {r:.3f} | {100*math.log(r)/gap:.0f}% |")
for n, t in (("vj base", vj), ("stack10", s10), ("alygg77", al)):
    print(f"board geomean {n}: {board(t):.4f}")
