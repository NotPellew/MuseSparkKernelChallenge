# kl_probe: opcode mix of each moe_gemm (PR0) in an sm_90a SASS dump, inside the span from the first to the last HMMA
# (= the unrolled dequant+MMA loop bodies). Usage: sass_count.py dump.sass
import re, sys, collections
funcs, cur = {}, None
for ln in open(sys.argv[1]):
    m = re.search(r"Function : (\S+)", ln)
    if m: cur = m.group(1); funcs[cur] = []; continue
    m = re.match(r"\s+/\*[0-9a-f]{4,}\*/\s+(@!?U?P\w+\s+)?([A-Z][A-Z0-9_.]*)", ln)
    if m and cur: funcs[cur].append(m.group(2))
GROUP = {"ALU (LOP3/SHF/PRMT/IADD3/ISETP/SEL/MOV...)": ("LOP3", "SHF", "PRMT", "IADD3", "ISETP", "SEL", "MOV", "LEA", "SHL", "SHR", "IABS", "VIADD", "UIADD3", "ULOP3", "UMOV", "USHF", "ULEA", "UISETP", "USEL", "UPRMT", "R2UR", "S2R", "S2UR", "CS2R"),
         "FMA pipe (IMAD/HMUL2/HFMA2/FMUL/FFMA)": ("IMAD", "HMUL2", "HFMA2", "FMUL", "FFMA", "FADD", "HADD2", "IMUL"),
         "MMA (HMMA)": ("HMMA",), "global loads (LDG/LDGSTS/UBLKCP)": ("LDG", "LDGSTS", "UBLKCP", "UTMALDG", "CCTL"),
         "shared (LDS/STS/LDSM)": ("LDS", "STS", "LDSM"), "branch/sync/other": ()}
def grp(op):
    b = op.split(".")[0]
    for g, ops in GROUP.items():
        if b in ops: return g
    return "branch/sync/other"
for f, ops in funcs.items():
    if "moe_gemm" not in f: continue
    dsse = int(re.findall(r"Li(\d+)E", f)[4])
    if (dsse // 65536) % 4: continue   # skip the PR lab variants
    idx = [i for i, o in enumerate(ops) if o.startswith("HMMA")]
    if not idx: continue
    span = ops[idx[0]:idx[-1] + 1]
    c = collections.Counter(o.split(".")[0] for o in span)
    g = collections.Counter(grp(o) for o in span)
    n = c["HMMA"]
    tp = re.findall(r"Li(\d+)E", f)
    print(f"\nmoe_gemm<{','.join(tp)}> gated={'Lb1E' in f.split('Li'+tp[4]+'E')[1][:4]}  total {len(ops)} instr, loop span {len(span)}, HMMA {n}")
    for k, v in g.most_common(): print(f"   {k:45s} {v:6d}  {v / n:6.2f} per HMMA")
    print("   top opcodes:", ", ".join(f"{k} {v}" for k, v in c.most_common(14)))
