"""Usage: sass_loops.py <sass file> <function substring> -> per loop containing HMMA: instruction class counts."""
import re, sys, collections
txt = open(sys.argv[1]).read()
funcs = re.split(r"\n\s+Function : ", txt)
want = sys.argv[2]
PIPE = {
 'alu': ('LOP3','SHF','PRMT','IADD3','ISETP','SEL','LEA','FSEL','IMNMX','FSETP','PLOP3','VIADD','IABS','BMSK','SGXT','LOP','FMNMX','VIMNMX','HSETP2','R2P','P2R','POPC','FLO','BREV'),
 'fma': ('IMAD','FFMA','FMUL','FADD','HMUL2','HFMA2','HADD2','IMUL','FMNMX','FCHK'),
 'mov': ('MOV','UMOV','SHFL'),
 'mem': ('LDG','LDS','STS','STG','LDSM','LDGSTS','LD.','ST.','RED','ATOM','LDL','STL','ATOMS','UBLKCP','LDGDEPBAR','DEPBAR'),
 'tensor': ('HMMA',),
 'ctrl': ('BRA','BAR','BSYNC','BSSY','WARPSYNC','EXIT','YIELD','NOP','CALL','RET','NANOSLEEP','SYNCS','ACQBULK','ELECT','VOTE','S2R','CS2R','S2UR','R2UR','UIADD3','ULDC','ULOP3','USHF','UISETP','UIMAD','USEL','UPRMT','ULEA','PLOP3'),
 'mufu': ('MUFU','F2F','I2F','F2I','F2FP','I2FP','F2IP'),
}
def cls(op):
    base = op.split('.')[0]
    if base.startswith('U') and base not in ('UBLKCP',) and base in PIPE['ctrl']: return 'uniform'
    for k, v in PIPE.items():
        if base in v or any(op.startswith(p) for p in v if p.endswith('.')): return k
    return 'other:' + base
for f in funcs[1:]:
    name = f.split("\n", 1)[0].strip()
    if want not in name: continue
    ins = []
    for l in f.split("\n"):
        m = re.search(r"/\*([0-9a-f]{4,})\*/\s+(.*?);", l)
        if not m: continue
        addr = int(m.group(1), 16); body = m.group(2).strip()
        body = re.sub(r"^@!?U?P[T0-9]+\s+", "", body)
        op = body.split()[0] if body else ''
        ins.append((addr, op, body))
    print("==", name, "static instrs", len(ins), "SASS KB", len(ins)*16/1024)
    idx = {a: i for i, (a, _, _) in enumerate(ins)}
    loops = []
    for i, (a, op, b) in enumerate(ins):
        if op.startswith('BRA'):
            m = re.search(r"0x([0-9a-f]+)", b)
            if m:
                t = int(m.group(1), 16)
                if t <= a and t in idx:
                    loops.append((idx[t], i))
    for s, e in sorted(loops, key=lambda x: x[1]-x[0]):
        body = ins[s:e+1]
        c = collections.Counter(cls(op) for _, op, _ in body)
        nh = c.get('tensor', 0)
        if nh == 0: continue
        ops = collections.Counter(op.split('.')[0] for _, op, _ in body)
        print(f" loop {ins[s][0]:#x}-{ins[e][0]:#x} n={len(body)} HMMA={nh} per HMMA: " + " ".join(f"{k}={v/nh:.2f}" for k, v in sorted(c.items())))
        print("   top ops:", ", ".join(f"{k}:{v}" for k, v in ops.most_common(22)))
