#!/usr/bin/env python3
"""D0 (desk, 0 box): per-kernel critical-path attribution from existing stack8d nsys traces.
excl_i = end_i - max(end_{i-1}, start_i)  (sum over kernels = replay span; PDL overlap is credited to the predecessor).
Pre-wait time a kernel spends inside its predecessor's window is reported as 'overlap_i' = max(0, end_{i-1} - start_i).
Byte floors: dense weights from reference.py's byte formula (REF_MB); the MoE from the moe_w4a16 TASK floors.
(ncu table_met.csv is still read but only as a cross-check: its cache-control-none dram bytes undercount L2-resident weights.)
Rule A credits PDL overlap to the predecessor, rule B to the successor; both sum to the span.
Usage: d0_chain.py h200/results/s8d_nsys h200/results/s8d_ncu/table_met.csv"""
import csv, sys, statistics as st, os, re
nsdir, met = sys.argv[1], sys.argv[2]
def short(n):
    if 'moe_fused' in n: return 'moe_fused'
    if 'attn_kernel' in n: return 'attn'
    m = re.match(r'void sk2_kernel<\(int\)(\d+), \(int\)(\d+), \(int\)(\d+)', n)
    if m: return f'sk2<{m.group(1)},{m.group(2)},{m.group(3)}>'
    return n.split('(')[0][:22]
TARGET_PCT = 5.2   # rank 50 needs +5.2 % on the decode board (2.1229x -> 2.2325x, read 2026-10-30 17:28Z)
BW = 4.8          # TB/s = MB/us; the reference SOL's basis (nominal, NOT an achievable floor: C1 arm (a) gives that)
MOE_FLOOR = {1: 11.4, 8: 37.3, 16: 52.5}   # moe_w4a16 TASK.md floors at bs 1/8/16 (APPROXIMATE for the in-layer routing)
# Dense weight bytes from reference.py's own speed_of_light byte formula (bf16; HIDDEN 8192, Q 1024, KV 128, D_EXPERT 4096;
# the unpooler computes only UNPOOL_SLICE = HIDDEN/8 columns up to SLICED_MAX_TOKENS = 8 tokens). Fix 2026-10-30 (T3, after
# KernelLab 30y's question): the first D0 took ncu dram bytes under --cache-control none, which UNDERCOUNT weights left in L2
# between ncu replay passes (e.g. un 6.05 MB vs the 8.39 MB slice, 48 MB vs 67 MB at T16), so the floors were too low.
REF_MB = {"qkv": 2304 * 8192 * 2 / 1e6, "o": 8192 * 1024 * 2 / 1e6, "pr": 4096 * 8192 * 2 / 1e6,
          "un_sliced": 1024 * 4096 * 2 / 1e6, "un_full": 8192 * 4096 * 2 / 1e6}
# kernel order in stack8d sliding (s8d_nsys); ncu table_met.csv names the four sk2 roles
ROLES = {1: ['qkv', 'attn', 'o', 'pr', 'moe', 'un', 'bnd'], 8: ['qkv', 'attn', 'o', 'pr', 'moe', 'un', 'bnd'],
         16: ['qkv', 'attn', 'o', 'bnd', 'pr', 'moe', 'un', 'bnd']}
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
    ex2 = {i: [] for i in range(len(names))}
    ex = {i: [] for i in range(len(names))}; ov = {i: [] for i in range(len(names))}; du = {i: [] for i in range(len(names))}; spans = []
    for rp in reps:
        if [k[2] for k in rp] != names: continue
        spans.append((rp[-1][1] - rp[0][0]) / 1e3); pe = None
        for i in range(len(rp)):   # rule B: overlap credited to the SUCCESSOR (kernel i owns [s_i, min(e_i, s_{i+1})])
            ex2[i].append(((min(rp[i][1], rp[i+1][0]) if i + 1 < len(rp) else rp[i][1]) - rp[i][0]) / 1e3)
        for i, (s, e, n) in enumerate(rp):
            ex[i].append((e - (max(pe, s) if pe else s)) / 1e3); ov[i].append(max(0, (pe or s) - s) / 1e3); du[i].append((e - s) / 1e3); pe = max(pe or e, e)
    sp = st.median(spans)
    print(f'\n== T{T}: {len(spans)} replays, span median {sp:.2f} us; +{TARGET_PCT} % on the board if every shape moves '
          f'proportionally = {sp * (1 - 1 / (1 + TARGET_PCT / 100)):.2f} us off this span (box clock, ratio-valid)')
    print(f'{"kernel":18s} {"dur":>7s} {"exclA":>7s} {"exclB":>7s} {"ovl":>6s} {"floor":>7s} {"excessA":>8s} {"excessB":>8s}')
    role = ROLES.get(T)
    tot = {'A': {}, 'B': {}}
    for i, n in enumerate(names):
        r = role[i] if role else None
        fl = None
        if r == 'moe': fl = MOE_FLOOR[T]
        elif r == 'bnd': fl = 0.0
        elif r in ('qkv', 'o', 'pr'): fl = REF_MB[r] / BW
        elif r == 'un': fl = REF_MB['un_sliced' if T <= 8 else 'un_full'] / BW
        a, b = st.median(ex[i]), st.median(ex2[i])
        xa = None if fl is None else a - fl; xb = None if fl is None else b - fl
        if xa is not None:
            g = 'dense' if r in ('qkv', 'o', 'pr', 'un') else r
            tot['A'][g] = tot['A'].get(g, 0) + xa; tot['B'][g] = tot['B'].get(g, 0) + xb
        f = lambda v: '      —' if v is None else f'{v:7.2f}'
        print(f'{(r or n):18s} {st.median(du[i]):7.2f} {a:7.2f} {b:7.2f} {st.median(ov[i]):6.2f} {f(fl)} {f(xa)} {f(xb)}')
    if role:
        print('excess by group (rule A / rule B): ' + ', '.join(f'{g} {tot["A"][g]:.1f} / {tot["B"][g]:.1f}' for g in tot['A']))
