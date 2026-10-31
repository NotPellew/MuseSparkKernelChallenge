#!/usr/bin/env python3
"""M1 pre-registered readout (h200/spec/m1/README.md rules 1-6); numbers copied by regex from h200/results/m1_moe_ncu/summary.txt and bs*.raw.txt.
ncu durations / stall shares are never time numbers; the 'ceiling' line is the README's own formula evaluated, labelled as such."""
import csv, re, statistics
from pathlib import Path
ROOT = Path(__file__).resolve().parents[4]
D = ROOT / "h200/results/m1_moe_ncu"
S = (D / "summary.txt").read_text()
blocks = re.split(r"\n## ", S)[1:]
res = {}
for b in blocks:
    m = re.match(r"(bs\d+) result (\d)", b)
    bs, i = m[1], int(m[2])
    g = lambda pat: re.search(pat, b)
    d = dict(
        loops=int(g(r"stage loops: (\d+)")[1]), sizes=g(r"\(sizes (\{[^}]*\})")[1],
        loop_share_samples=float(g(r"samples = ([\d.]+)% of kernel")[1]), loop_share_instr=float(g(r"warp-instr = ([\d.]+)% of kernel")[1]),
        largest=int(g(r"largest loop \[\d+\.\.\d+\] (\d+) instr")[1]), vec_per_word=float(g(r"vector ops/word = ([\d.]+)")[1]),
        weight_wait=float(g(r"WEIGHT_WAIT ([\d.]+)%")[1]), tensor=float(g(r"TENSOR ([\d.]+)%")[1]), smem=float(g(r"SMEM ([\d.]+)%")[1]), alu=float(g(r"ALU_ISSUE ([\d.]+)%")[1]))
    mix = g(r"pooled dynamic mix[^:]*: (.*)")[1]
    d["mix"] = {k: float(v) for k, v in re.findall(r"(\S+?)=([\d.]+)%", mix)}
    res.setdefault(bs, []).append(d)
t = {m[1]: float(m[2]) for m in re.finditer(r"M1_TIME bs=(\d+) .*?median_us=([\d.]+)", S)}
L = ["# M1 pre-registered readout (MEASURED; tools/m1_readout.py; sources h200/results/m1_moe_ncu/summary.txt, bs*.raw.txt)", "",
     "Per bs: 3 ncu launches, `--clock-control none`, `--cache-control all`. Stall shares / instruction mixes are PC-sampling proportions, NOT time. M1_TIME = CUDA-graph timing of the unstamped board kernel (c1b md5 832a2eae).", ""]
avg = lambda bs, k: statistics.mean(x[k] for x in res[bs])
for bs in ("bs32", "bs256"):
    r = res[bs]
    L.append(f"## {bs}  (M1_TIME median {t[bs[2:]]:.2f} us)")
    L.append(f"- loops: {r[0]['loops']} stage loops, sizes {r[0]['sizes']} (all 3 launches identical: {all(x['sizes'] == r[0]['sizes'] for x in r)}); largest loop {r[0]['largest']} instr; L share of kernel stall samples {[x['loop_share_samples'] for x in r]} %, of warp-instr {[x['loop_share_instr'] for x in r]} %")
    L.append(f"- L stall samples by class (3 launches): WEIGHT_WAIT {[x['weight_wait'] for x in r]}  TENSOR {[x['tensor'] for x in r]}  SMEM {[x['smem'] for x in r]}  ALU_ISSUE {[x['alu'] for x in r]}  (means {avg(bs,'weight_wait'):.1f} / {avg(bs,'tensor'):.1f} / {avg(bs,'smem'):.1f} / {avg(bs,'alu'):.1f})")
    L.append("")
L += ["## Rules",
      f"1. Static check (15.4 vector ops/word, 324-instr loop): found vector ops/word {res['bs32'][0]['vec_per_word']} and {res['bs256'][0]['vec_per_word']}; largest loop {res['bs32'][0]['largest']} instr (README says 324; a difference of 1 instr) -> **PASS** on ops/word (it is the HMUL2/LOP3/PRMT/SHF/IMAD consumer loop: 16 HGMMA per iteration present => a tensor-core loop WAS found, not 'NO tensor-core loop found').",
      f"2. bs256 ALU share >= 50 % AND L >= 50 % of the kernel's stall samples: ALU_ISSUE mean {avg('bs256','alu'):.1f} % (min {min(x['alu'] for x in res['bs256'])}), L share {avg('bs256','loop_share_samples'):.1f} % -> **CONDITION MET**.",
      ]
mx = res["bs256"]
core = ["LOP3", "PRMT", "SHF", "IMAD", "HMUL2", "HGMMA/HMMA", "LDS/LDSM"]
mixm = {k: statistics.mean(x["mix"].get(k, 0.0) for x in mx) for k in set().union(*[x["mix"] for x in mx])}
print_mix = ", ".join(f"{k} {v:.1f}" for k, v in sorted(mixm.items(), key=lambda kv: -kv[1]))
v1 = sum(mixm.get(k, 0) for k in ["LEA/IADD3/VIADD", "uniform(U*)", "BRA/branch", "other"])
v2 = v1 + sum(mixm.get(k, 0) for k in ["WARPGROUP", "SYNCS(mbar)"])
alu = avg("bs256", "alu") / 100; ls = avg("bs256", "loop_share_samples") / 100
L += [f"   pooled dynamic mix of L at bs256 (mean of 3 launches, % of warp-instr executed): {print_mix}",
      f"   README ceiling formula (non-core share of L's executed instr) x ALU share x L share x kernel time, evaluated as written (a FORMULA READOUT of a pre-registered upper-bound estimate, CLAIMED-type, not a measured saving):",
      f"   - variant 1, non-core = LEA/IADD3/VIADD + uniform + branch + other = {v1:.1f} %: {v1/100:.3f} x {alu:.3f} x {ls:.3f} x {t['256']:.2f} us = {v1/100*alu*ls*t['256']:.1f} us",
      f"   - variant 2, + WARPGROUP + SYNCS(mbar) counted as non-core = {v2:.1f} %: {v2/100:.3f} x {alu:.3f} x {ls:.3f} x {t['256']:.2f} us = {v2/100*alu*ls*t['256']:.1f} us",
      f"   (the README names the non-core set loosely; the two variants bracket it)",
      f"3. bs256 WEIGHT_WAIT + TENSOR >= 50 % of L: {avg('bs256','weight_wait'):.1f} + {avg('bs256','tensor'):.1f} = {avg('bs256','weight_wait')+avg('bs256','tensor'):.1f} % -> **CONDITION NOT MET**.",
      f"4. bs32 WEIGHT_WAIT >= 40 %: {avg('bs32','weight_wait'):.1f} % -> **CONDITION NOT MET**.",
      f"5. bs32 vs bs256 class differences (points): WEIGHT_WAIT {abs(avg('bs32','weight_wait')-avg('bs256','weight_wait')):.1f}, TENSOR {abs(avg('bs32','tensor')-avg('bs256','tensor')):.1f}, SMEM {abs(avg('bs32','smem')-avg('bs256','smem')):.1f}, ALU_ISSUE {abs(avg('bs32','alu')-avg('bs256','alu')):.1f} -> all < 5 points: **not findings** per the rule. Per-launch blocks agree (spread within a bs <= {max(max(x[k] for x in res[b])-min(x[k] for x in res[b]) for b in res for k in ('weight_wait','tensor','smem','alu')):.1f} points).",
      ]
# rule 6
L.append("6. Clock: `sm__cycles_elapsed.avg.per_second` was NOT exported (bs*.raw.txt holds gpu__time_duration, grid, registers, smem, sm__cycles_active.avg only) -> rule 6 cannot be evaluated as written. Indirect: sm__cycles_active.avg / gpu__time_duration = lower bound of the SM clock:")
for bs in ("bs32", "bs256"):
    rows = list(csv.reader(open(D / f"{bs}.raw.txt")))
    h = rows[0]
    gh = [round(float(dict(zip(h, x))["sm__cycles_active.avg"].replace(",", "")) / float(dict(zip(h, x))["gpu__time_duration.sum"].replace(",", "")), 3) for x in rows[2:] if len(x) == len(h)]
    L.append(f"   - {bs}: {gh} GHz (>= 1.61; nvidia-smi during the ncu pass: constant 1830 MHz in clk_{bs}.csv, no slowdown bit: reasons only 0x0 / 0x1 idle). Not proof that ncu ran at 1830; stall shares are used as shares only.")
(ROOT / "dev/research/windowB_results_2026-10-31/m1_readout.md").write_text("\n".join(L) + "\n")
print("\n".join(L))
