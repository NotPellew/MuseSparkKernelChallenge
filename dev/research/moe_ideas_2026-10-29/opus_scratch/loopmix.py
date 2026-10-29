"""Opcode mix of the first skinny unit loop (phase A) per warp per unit: region from the first full-barrier wait
(SYNCS.PHASECHK on the ring) to the following BAR.SYNC 0x1 (the per-unit CTA_SYNC), in moe_fused<false>."""
import re, sys, collections
def fn_lines(path, which='_ZN3okc9moe_fusedILb0EEEvNS_6ParamsE'):
    out, cur = [], None
    for ln in open(path):
        m = re.search(r'Function : (\S+)', ln)
        if m: cur = m.group(1); continue
        if cur == which: out.append(ln)
    return out
ALU = {'LOP3', 'SHF', 'IADD3', 'LEA', 'ISETP', 'PRMT', 'SEL', 'IABS', 'BMSK', 'SGXT', 'FLO', 'POPC', 'BREV', 'LOP'}
for path in sys.argv[1:]:
    L = [l for l in fn_lines(path) if re.match(r'\s+/\*[0-9a-f]{4}\*/', l)]
    ops = [re.sub(r'^\s+/\*[0-9a-f]{4}\*/\s+', '', l).split(';')[0] for l in L]
    nh = sum('HMMA' in o for o in ops)
    if nh == 0: print(path[:12], 'no HMMA'); continue
    first = next(i for i, o in enumerate(ops) if 'HMMA' in o)
    st = max(i for i in range(first) if 'SYNCS.PHASECHK' in ops[i])
    en = next(i for i in range(first, len(ops)) if 'BAR.SYNC' in ops[i] and '0x1,' in ops[i])
    body = [re.sub(r'^@!?U?P[0-9T]+\s+', '', o).split()[0].split('.')[0] for o in ops[st:en + 1]]
    c = collections.Counter(body)
    alu = sum(v for k, v in c.items() if k in ALU)
    imad = c.get('IMAD', 0)
    fma = c.get('HMUL2', 0) + c.get('HFMA2', 0) + c.get('FADD', 0) + c.get('FMUL', 0) + c.get('FFMA', 0)
    print(f'{path[:12]}  instr {len(body)}  HMMA {c.get("HMMA",0)}  ALU-pipe {alu}  IMAD {imad}  FP {fma}  LDS {c.get("LDS",0)}  '
          f'top {c.most_common(8)}')
