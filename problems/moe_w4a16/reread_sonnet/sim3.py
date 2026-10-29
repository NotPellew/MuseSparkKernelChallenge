#!/usr/bin/env python3
"""L2 LRU model (see sim.py) fed with the REAL device mapping dumped by rr_test (RR_DUMP). MODELED.
usage: sim3.py bs nseeds cap [jit]  -> compares c1b layout (sim.py 'current', 64-token chunks) vs the dumped RR layout."""
import os, subprocess, sys, random
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import sim, sim2
from sim import CA, CB, G

def run_dump(counts_list):
    inp = "\n".join(" ".join(map(str, c)) for c in counts_list) + "\n"
    env = dict(os.environ, RR_DUMP="/tmp/rr_dump.txt")
    r = subprocess.run([os.path.join(HERE, "rr_test")], input=inp, text=True, capture_output=True, env=env)
    assert " fails 0" in r.stdout, r.stdout[-400:]
    cases, cur = [], None
    for ln in open("/tmp/rr_dump.txt"):
        w = ln.split()
        if w[0] == "CASE":
            cur = dict(ranges={0: [], 1: []}, map={}, jobs=[]); cases.append(cur)
        elif w[0] == "RANGES": cur["ranges"][int(w[1])].append((int(w[3]), int(w[4])))
        elif w[0] == "MAP": cur["map"][int(w[1])] = list(map(int, w[2:]))
        elif w[0] == "JOB": cur["jobs"].append((int(w[2]), int(w[3])))
    return cases

def dram_real(case, cap, jit=False, seed=0):
    r = random.Random(seed)
    skew = [abs(r.gauss(0, 225)) if jit else 0.0 for _ in range(G)]
    rate = [r.gauss(1, 0.03) if jit else 1.0 for _ in range(G)]
    miss = tot = 0; uniq = set()
    for pb in (0, 1):
        mp = case["map"][pb]; ev = []
        for c, (a, b) in enumerate(case["ranges"][pb]):
            seq = list(range(a, b))
            if pb == 0 and (b & 15) != 0 and b > a:
                ue = ((b - 1) >> 4) << 4
                if ue > a: seq = list(range(ue, b)) + list(range(a, ue))
            t = skew[c]
            for g in seq:
                j, s = divmod(mp[g], 1000)
                e, tok = case["jobs"][j]
                ev.append((t, (e, s)))
                t += sim.stage_cost(pb, tok) * rate[c]
        ev.sort(key=lambda z: z[0]); lru = {}
        for t, key in ev:
            k = (pb,) + key; tot += 1; uniq.add(k)
            if k in lru: del lru[k]
            else:
                miss += 1
                if len(lru) >= cap: lru.pop(next(iter(lru)))
            lru[k] = 1
    return miss, len(uniq), tot

if __name__ == "__main__":
    bs = int(sys.argv[1]); ns = int(sys.argv[2]); cap = int(sys.argv[3]); jit = len(sys.argv) > 4 and sys.argv[4] == "jit"
    counts = [sim.routing_counts(bs, s) for s in range(ns)]
    cases = run_dump(counts)
    # cases only list non-empty; align with counts that have jobs
    a_cur = [0, 0]; a_rr = [0, 0]; n = 0; ex_tot = 0
    for cnt, case in zip([c for c in counts if any(c)], cases):
        jobs = sim.jobs_from_counts(cnt)
        ex = len(jobs) - sum(1 for x in cnt if x)
        if ex == 0: continue
        n += 1; ex_tot += ex
        mi_c, un_c, t_c = sim2.dram(jobs, "current", cap)
        mi_r, un_r, t_r = dram_real(case, cap, jit)
        a_cur[0] += mi_c - un_c; a_cur[1] += t_c - un_c
        a_rr[0] += mi_r - un_r; a_rr[1] += t_r - un_r
    print(f"bs{bs} splitcalls {n}/{ns} mean extra reads {ex_tot / max(n,1):.2f}: reread bytes missing in L2 (share of the extra reads): c1b {a_cur[0] / a_cur[1] * 100:.0f}% -> RR {a_rr[0] / a_rr[1] * 100:.0f}%  (cap {cap} pieces{' jit' if jit else ''})")
