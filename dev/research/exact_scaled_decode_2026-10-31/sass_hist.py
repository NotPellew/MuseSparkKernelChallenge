#!/usr/bin/env python3
"""Opcode histogram per kernel of a cuobjdump -sass listing (static; not time). Writes receipts/ledger_sass.json."""
import re, sys, json, os, collections
HERE = os.path.dirname(os.path.abspath(__file__))
txt = open(os.path.join(HERE, "cuda", "ledger_kernels.sass")).read()
kernels = {}
cur = None
for line in txt.splitlines():
    m = re.match(r"\s*Function : (\w+)", line)
    if m:
        cur = m.group(1); kernels[cur] = []; continue
    m = re.match(r"\s*/\*[0-9a-f]{4}\*/\s+(@!?U?P\w+\s+)?([A-Z0-9_.]+)", line)
    if m and cur:
        kernels[cur].append(m.group(2))
PIPE = {  # CLAIMED mapping of opcode family -> issue pipe class (no measurement)
    "HFMA2": "FMA(half2/bf16x2)", "HMUL2": "FMA(half2/bf16x2)", "IMAD": "FMA(int mul-add)", "FFMA": "FMA", "FMUL": "FMA",
    "LOP3": "ALU", "SHF": "ALU", "IADD3": "ALU", "PRMT": "ALU", "LEA": "ALU", "SEL": "ALU", "ISETP": "ALU", "MOV": "ALU(mov)", "I2F": "XU",
    "LDG": "LSU", "STG": "LSU", "LDS": "LSU", "EXIT": "ctl", "BRA": "ctl", "NOP": "nop", "S2R": "misc", "S2UR": "misc", "ULDC": "uniform", "LDC": "LSU/const",
}
out = {}
for k, ops in kernels.items():
    h = collections.Counter(o.split(".")[0] for o in ops)
    compute = {o: n for o, n in h.items() if o not in ("LDG", "STG", "EXIT", "BRA", "NOP", "S2R", "S2UR", "ULDC", "LDC", "MOV", "UMOV", "CS2R", "UIADD3", "UIMAD", "ULOP3", "UISETP", "ISETP", "S2R", "BAR", "USHF", "ULEA")}
    out[k] = {"total_instr": len(ops), "hist": dict(h.most_common()), "decode_ops_excl_ld_st_ctl_mov": sum(compute.values()),
              "decode_hist": dict(sorted(compute.items(), key=lambda x: -x[1]))}
    byp = collections.Counter()
    for o, n in compute.items():
        byp[PIPE.get(o, "other")] += n
    out[k]["by_pipe_CLAIMED"] = dict(byp)
json.dump(out, open(os.path.join(HERE, "receipts", "ledger_sass.json"), "w"), indent=1)
for k, v in out.items():
    print(k, v["total_instr"], "decode ops", v["decode_ops_excl_ld_st_ctl_mov"], v["decode_hist"], v["by_pipe_CLAIMED"])
