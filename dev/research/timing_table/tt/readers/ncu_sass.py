"""ncu SourceCounters reader: warp-stall SAMPLES by SASS instruction class (the "phase split from ncu PC-sampling share").

Input: `ncu --import ... --page source --print-source sass --csv` style CSV (h200/results/s8d_ncu/sec.sass.csv): per kernel a
`"Kernel Name",<name>` row, a header row starting `"Address","Source","Warp Stall Sampling (All Samples)",...`, then one row
per SASS instruction.  Phase = opcode class of the instruction the stall is attributed to.

THESE SHARES ARE DESCRIPTIVE ONLY.  Phases overlap (loads under MMA) and a stall is charged to the instruction that waits,
not to the one that causes it, so a share is NOT a time and gives NO per-phase time-to-gain (table cells say 'n/a (share only)').
"""
import csv
import re
from collections import OrderedDict

from ..model import PhaseObs

# first match wins; applied to the opcode (first token after an optional predicate)
CLASSES = [
    ("mma (HGMMA/HMMA/IMMA)", r"^(HGMMA|HMMA|IMMA|DMMA|UTCMMA|WARPGROUP)"),
    ("barrier / wait (BAR, mbarrier SYNCS, DEPBAR, fences)", r"^(BAR|SYNCS|DEPBAR|WARPSYNC|MEMBAR|FENCE|NANOSLEEP|ERRBAR|CCTL)"),
    ("atomics / reductions (ATOM, RED)", r"^(ATOM|RED|UREDG|UBLKRED)"),
    ("global load / TMA issue (LDG, UTMALDG, UBLKCP, cp.async)", r"^(LDG|LDGSTS|LDGDEPBAR|UTMALDG|UBLKCP|UTMAPF|ULDC|LD\b|LDC)"),
    ("shared-memory operand traffic (LDS, LDSM, STS)", r"^(LDS|LDSM|STS|ATOMS|ULEA|UIADD)"),
    ("store / epilogue (STG, UTMASTG)", r"^(STG|ST\b|UTMASTG|STL|STAS)"),
    ("dequant / ALU / address math", r".*"),
]
# ULDC/UIADD etc. are uniform-datapath bookkeeping; they fall into the classes above only by prefix and are labelled as such.


def opcode(src):
    s = src.strip()
    s = re.sub(r"^@!?U?P\w+\s+", "", s)
    return s.split()[0].split(".")[0] if s else ""


def classify(src):
    op = opcode(src)
    for label, pat in CLASSES:
        if re.search(pat, op):
            return label
    return CLASSES[-1][0]


def read(path):
    """-> OrderedDict[(kernel_name, occurrence)] = {class: samples}; consecutive duplicate blocks are kept (callers dedupe)"""
    blocks = []
    name = hdr = cur = None
    with open(path, newline="") as fh:
        for r in csv.reader(fh):
            if not r:
                continue
            if r[0] == "Kernel Name":
                name, cur, hdr = r[1], OrderedDict(), None
                blocks.append((name, cur))
                continue
            if r[0] == "Address":
                hdr = r
                idx = r.index("Warp Stall Sampling (All Samples)")
                continue
            if cur is not None and hdr is not None and len(r) > idx:
                try:
                    smp = int(r[idx])
                except ValueError:
                    continue
                c = classify(r[1])
                cur[c] = cur.get(c, 0) + smp
    return blocks


def dedupe_consecutive(blocks):
    out = []
    for name, d in blocks:
        if out and out[-1][0] == name:
            continue
        out.append((name, d))
    return out


def phase_obs(candidate, problem, case, role, classes, source, pass_name="ncu SourceCounters PC sampling, all warp-stall samples"):
    tot = sum(classes.values())
    obs = []
    for i, (lab, smp) in enumerate(sorted(classes.items(), key=lambda kv: -kv[1])):
        if smp == 0:
            continue
        obs.append(PhaseObs(candidate=candidate, problem=problem, case=case, kernel_role=role, phase=lab, share=smp / tot,
                            method="ncu_share", source=source, pass_name=pass_name, order=100 + i,
                            note=f"{smp} of {tot} warp-stall samples"))
    return obs
