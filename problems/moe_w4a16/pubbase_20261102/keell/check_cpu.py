"""CPU proofs from AST-selected packers; never imports/executes an upstream module."""
import ast, hashlib, json, py_compile, random
from pathlib import Path
import torch

torch.set_num_threads(1)
here = Path(__file__).resolve().parent
rows = []
def check(name, condition):
    assert condition, name
    rows.append({'name': name, 'pass': True})

def helpers(path):
    tree = ast.parse(path.read_text())
    names = {'_stored_pos', '_split_nibbles', '_scatter_code_bits', '_pack_codes', '_pack_scales',
             '_sc6_ok', '_sc6_wgs', '_pack_codes_nat', '_kperm_src', '_kperm_codes', '_kperm_rows', '_wgs_copy', '_scales_prmt_exact'}
    ns = {'torch': torch, 'DQ7': True, '_REG_HJ': [(0, 0), (1, 0), (0, 2), (1, 2)]}
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), ns)
    ns['_POS'] = ns['_stored_pos']()
    return ns

for fn in ('cand_keell_orig.py', 'cand_keell_p.py'):
    path = here / fn
    py_compile.compile(str(path), cfile='/tmp/' + fn + '.pyc', doraise=True)
    check(fn + ': AST/py_compile', True)
    check(fn + ': first line', path.read_bytes().splitlines()[0] == b'# okc: problem=muse_moe_w4a16')
    ns = helpers(path)
    check(fn + ': scatter bits bijection', sorted(ns['_POS'].values()) == list(range(32)))
    k = ns['_kperm_src']()
    check(fn + ': KPERM3 bijection', torch.equal(k.sort().values, torch.arange(256)))
    # Inverse of natural-k + KPERM3 + scatter, independently map each word bit to a logical (row,K) coordinate.
    gen = torch.Generator().manual_seed(73019)
    codes = torch.randint(256, (256, 2048), dtype=torch.uint8, generator=gen)
    sf = torch.randint(0x40, 0x7f, (256, 256), dtype=torch.uint8, generator=gen)
    r = torch.arange(256)
    packed = ns['_wgs_copy'](codes, sf.view(torch.float8_e4m3fn), r, False).view(1, 16, 4, 9216)
    cb = packed[..., :8192].contiguous().view(torch.int32).to(torch.int64) & 0xffffffff
    w = cb.view(1,16,4,4,4,32,4).permute(0,2,4,1,3,6,5).contiguous().view(16,256,32)
    # w[rb16, k16 step, lane(g,t)] -> nibbles natural MMA order of permuted K.
    decoded = torch.zeros((256,4096), dtype=torch.uint8)
    for reg,(h,q) in enumerate(((0,0),(1,0),(0,1),(1,1))):
        for up in range(2):
            nib = torch.zeros_like(w)
            for bit in range(4):
                nib |= ((w >> ns['_POS'][(reg,up,bit)]) & 1) << bit
            for g in range(8):
                for t in range(4):
                    decoded[torch.arange(16)[:,None]*16+8*h+g,
                            torch.arange(256)[None,:]*16+8*q+2*t+up] = nib[:,:,4*g+t].to(torch.uint8)
    logical = torch.empty_like(decoded)
    perm = (torch.arange(4096)//256)*256+k[torch.arange(4096)%256]
    logical[:,perm] = decoded
    expect = torch.stack((codes & 15,codes >> 4),-1).view(256,4096)
    check(fn + ': full 256x4096 WGS code roundtrip', torch.equal(logical,expect))
    # Scale address: [ub,st,q,warp,g,t,j,h] -> same original block for all lg.
    scales = packed[...,8192:].contiguous().view(1,16,4,4,8,4,4,2)
    for lg in range(4):
        for j in range(4):
            for t in range(4):
                for h in range(2):
                    for g in range(8):
                        want = sf.view(1,4,4,2,8,16,4,4)[:,:,:,h,g,:,t,j].permute(0,3,1,2)
                        checkval = scales[:,:,:,:,g,t,j,h]
                        assert torch.equal(checkval, want)
                        # Four values of i stay in the same original /16 block.
                        assert all(int(k[16*(4*lg+j)+2*t+8*(i>>1)+(i&1)])//16 == 4*t+j for i in range(4))
    check(fn + ': WGS scale mapping all load groups/lanes/stages', True)
    compact = ns['_wgs_copy'](codes, sf.view(torch.float8_e4m3fn), r, True).view(1,16,4,8960)
    check(fn + ': SC6 preserves all code bytes', torch.equal(compact[...,:8192], packed[...,:8192]))
    cs = compact[...,8192:].contiguous().view(-1,768).to(torch.int64)
    ww,hh = cs[:,:512].reshape(-1,128,4),cs[:,512:].reshape(-1,128,2)
    bb = torch.cat((ww,hh),-1)
    residual6 = (bb[...,0]&3)|((bb[...,1]&3)<<2)|((bb[...,2]&3)<<4)
    residual7 = (bb[...,3]&3)|((bb[...,4]&3)<<2)|((bb[...,5]&3)<<4)
    rebuilt = torch.cat((bb>>2,residual6[...,None],residual7[...,None]),-1)+0x40
    check(fn + ': full SC6 WGS scale byte roundtrip', torch.equal(rebuilt.reshape(-1,1024).to(torch.uint8), packed[...,8192:].contiguous().view(-1,1024)))
    # Coupled gate/up permutation: both rows of every column stay paired.
    rr = torch.stack((torch.arange(512).view(-1,8), (512+torch.arange(512)).view(-1,8)),1).reshape(-1)
    kr = ns['_kperm_rows'](rr).view(-1,2,8)
    check(fn + ': gate/up paired under row permutation', torch.equal(kr[:,1,:]-kr[:,0,:],torch.full_like(kr[:,0,:],512)))
    check(fn + ': SC6 accepts 0x40..0x7f', ns['_sc6_ok'](torch.arange(0x40,0x80,dtype=torch.uint8)))
    check(fn + ': PRMT excludes NaN 0x7f', not ns['_scales_prmt_exact'](torch.tensor([0x7f],dtype=torch.uint8)))
    for bad in (0,7,8,63,128,255):
        check(fn + ': SC6 reject ' + str(bad), not ns['_sc6_ok'](torch.tensor([bad],dtype=torch.uint8)))
    # Actual SC6 kernel bit trick, including both residual bytes and every direct byte.
    # Exhaust all 4096 pairs v6/v7 and sweep every value of each direct field.
    residual = torch.arange(4096,dtype=torch.int64)
    v = torch.stack([(residual*(2*i+1)+i*11)%64 for i in range(6)]+[residual%64,residual//64],-1)
    def bperm(a,b,sel):
        vals = [((a>>(8*i))&255) for i in range(4)]+[((b>>(8*i))&255) for i in range(4)]
        out = torch.zeros_like(a)
        for i in range(4): out |= vals[(sel>>(4*i))&7]<<(8*i)
        return out
    for field in range(6):
        for value in range(64):
            vv = v.clone(); vv[:,field]=value
            s = (vv+0x40).to(torch.uint8).reshape(32,1024)
            ps = ns['_sc6_wgs'](s).view(32,768).to(torch.int64)
            Wb,Hb = ps[:,:512].reshape(4096,4),ps[:,512:].reshape(4096,2)
            W = sum(Wb[:,i]<<(8*i) for i in range(4)); H=Hb[:,0]|(Hb[:,1]<<8)
            X,Hm=W&0xfcfcfcfc,H&0xfcfc
            p6=((W&0x00030303)*0x04104000)&0xffffffff
            p7=(((H&0x0303)|(W&0x03000000))*0x10400004)&0xffffffff
            got=torch.stack([(bperm(X,torch.zeros_like(X),0x4140)*4+0x60006000)&0xffffffff,
                             (bperm(X,torch.zeros_like(X),0x4342)*4+0x60006000)&0xffffffff,
                             (bperm(Hm,torch.zeros_like(X),0x4140)*4+0x60006000)&0xffffffff,
                             (bperm(p6,p7,0x0703)*4+0x60006000)&0xffffffff],-1)
            bits=(vv+0x40)*16+0x5c00
            want=bits[:,0::2]|(bits[:,1::2]<<16)
            assert torch.equal(got,want), (fn,field,value)
    check(fn + ': actual SC6 decode exhaustive residual pairs x direct fields', True)

# Generic WGS LUT translation: all finite E4M3 bytes, including zero/subnormal/signed bytes.
lut=[]
for byte in range(256):
    sign,ex,mt=byte>>7,(byte>>3)&15,byte&7
    if ex==15 and mt==7: lut.append(0xffff);continue
    v=mt*2**-9 if ex==0 else (1+mt/8)*2**(ex-7)
    lut.append(int(torch.tensor((-v if sign else v)*2**64).bfloat16().view(torch.int16))&0xffff)
finite=torch.tensor([b for b in range(256) if (b&127)!=127])
expected=(finite.to(torch.uint8).view(torch.float8_e4m3fn).float()*2.0**64).bfloat16().view(torch.int16).to(torch.int64)&65535
check('generic WGS LUT exact all finite scale bytes',torch.equal(torch.tensor(lut)[finite],expected))
# Rounding counterexamples demonstrate the original boundary differences.
a = torch.tensor(1+1/256)
check('GEMM1 BF16 boundary changes nonlinear input', a.item()!=a.bfloat16().float().item())
y,nw = torch.tensor(1+1/256),torch.tensor(0.125,dtype=torch.bfloat16)
check('GEMM2 round-before-weight differs from round-after-weight',
      (y.bfloat16().float()*(1+nw.float()).bfloat16().float()).item() != (y*(1+nw.float())).bfloat16().float().item())
print(json.dumps({'scope':'CPU layout/bit arithmetic only; no GPU execution or performance evidence','checks':len(rows),'results':rows},indent=2))
