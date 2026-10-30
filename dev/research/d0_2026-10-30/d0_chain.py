#!/usr/bin/env python3
"""D0 (desk, 0 box): per-kernel critical-path attribution from existing stack8d nsys traces.
excl_i = end_i - max(end_{i-1}, start_i)  (sum over kernels = replay span; PDL overlap is credited to the predecessor).
Pre-wait time a kernel spends inside its predecessor's window is reported as 'overlap_i' = max(0, end_{i-1} - start_i).
Byte floors come from s8d_ncu table_met.csv (dram_rd_mb, cache-control none, ncu node replay = no predecessor L2 state).
Usage: d0_chain.py h200/results/s8d_nsys h200/results/s8d_ncu/table_met.csv"""
import csv, sys, statistics as st, os, re
nsdir, met = sys.argv[1], sys.argv[2]
def short(n):
    if 'moe_fused' in n: return 'moe_fused'
    if 'attn_kernel' in n: return 'attn'
    m = re.match(r'void sk2_kernel<\(int\)(\d+), \(int\)(\d+), \(int\)(\d+)', n)
    if m: return f'sk2<{m.group(1)},{m.group(2)},{m.group(3)}>'
    return n.split('(')[0][:22]
mb = {}
for r in csv.DictReader(open(met)):
    mb[(r['tag'].strip(), r['kernel'].strip())] = float(r['dram_rd_mb'])
for T in (1, 8, 16, 128, 256):
    f = os.path.join(nsdir, f's8d_T{T}_cuda_gpu_trace.csv')
    if not os.path.exists(f): continue
    rows = list(csv.DictReader(open(f)))
    reps, cur = [], None
    for r in rows:
        s, d = int(r['Start (ns)']), int(r['Duration (ns)'])
        if 'replica_flush' in r['Name']:
            cur = []; reps.append(cur); continue
        if cur is not None: cur.append((s, s + d, short(r['Name'])))
    reps = [sorted(x) for x in reps if x]
    names = [k[2] for k in reps[0]]
    ex = {i: [] for i in range(len(names))}; ov = {i: [] for i in range(len(names))}; du = {i: [] for i in range(len(names))}; spans = []
    for rp in reps:
        if [k[2] for k in rp] != names: continue
        spans.append((rp[-1][1] - rp[0][0]) / 1e3); pe = None
        for i, (s, e, n) in enumerate(rp):
            ex[i].append((e - (max(pe, s) if pe else s)) / 1e3); ov[i].append(max(0, (pe or s) - s) / 1e3); du[i].append((e - s) / 1e3); pe = max(pe or e, e)
    print(f'\n== T{T}: {len(spans)} replays, span median {st.median(spans):.2f} us')
    print(f'{"kernel":18s} {"dur":>7s} {"excl":>7s} {"ovl":>6s}')
    for i, n in enumerate(names):
        print(f'{n:18s} {st.median(du[i]):7.2f} {st.median(ex[i]):7.2f} {st.median(ov[i]):6.2f}')
