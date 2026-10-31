import sys,re,collections,glob,json
# per sass file: per function op histogram for okc::moe_fused<false>
def funcs(path):
    cur=None;out=collections.defaultdict(collections.Counter)
    for line in open(path):
        m=re.search(r'Function : (\S+)',line)
        if m: cur=m.group(1);continue
        m=re.match(r'\s+/\*[0-9a-f]{4,}\*/\s+(@!?U?P\w+\s+)?([A-Z][A-Z0-9_]*)(\.[A-Z0-9_.]+)?',line)
        if m and cur: out[cur][m.group(2)]+=1
    return out
for d in sys.argv[1:]:
    for f in sorted(glob.glob(d+'/*.sass')):
        for fn,c in funcs(f).items():
            if 'moe_fused' in fn and 'ILb0E' in fn:
                tot=sum(c.values())
                print(d,f[-12:-5],'tot',tot,' '.join(f'{k}={c[k]}' for k in ['HGMMA','HMMA','PRMT','LOP3','SHF','IMAD','IADD3','LDS','LDSM','F2FP','HADD2','HFMA2','FMUL','FFMA','I2F','LEA','SEL','BAR','SYNCS']))
