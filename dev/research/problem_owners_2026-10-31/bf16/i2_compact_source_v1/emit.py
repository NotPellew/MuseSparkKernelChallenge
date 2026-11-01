# SPDX-License-Identifier: Apache-2.0
"""Deterministic real CUDA sidecar delta, not a compiler or GPU launcher."""
import argparse
import hashlib
import json
from pathlib import Path
from pinned import inputs,packer_source,TEMPLATE_SHA
HERE=Path(__file__).resolve().parent

HELPER=r'''
// I2 delta: allocation-bound sidecar access; all broadcasts use a full warp.
template <bool COMPACT>
SM3D uint32_t i2_escape_entry(const uint32_t* esc, uint64_t words, int G, int gw, int lane) {
  if (G <= 0 || gw < 0 || gw >= G) asm volatile("trap;");
  if constexpr (!COMPACT) {
    if (words != (uint64_t)G * 32) asm volatile("trap;");
    return v18s_lde(esc + (uint64_t)gw * 32 + lane);
  } else {
    const uint64_t base = (uint64_t)G + 1;
    if (words < base) asm volatile("trap;");
    uint32_t begin = 0, end = 0;
    if (lane == 0) { begin = v18s_lde(esc + gw); end = v18s_lde(esc + gw + 1); }
    begin = __shfl_sync(0xffffffffu, begin, 0);
    end = __shfl_sync(0xffffffffu, end, 0);
    if (end < begin || end - begin > 32 || base + end > words) asm volatile("trap;");
    const uint32_t count = end - begin;
    return lane < count ? v18s_lde(esc + base + begin + lane) : 0xffffffffu;
  }
}
'''

REPLACEMENTS=[
 ('int CS, int OPT>','int CS, int OPT, bool ESC_COMPACT>',2),
 ('CS, OPT>;','CS, OPT, ESC_COMPACT>;',1),
 ('const uint32_t* __restrict__ esc, int m_arg','const uint32_t* __restrict__ esc, uint64_t esc_words, int m_arg',1),
 ('int64_t esc, int m, int N','int64_t esc, uint64_t esc_words, int m, int N',1),
 ('reinterpret_cast<const uint32_t*>(esc), m, N','reinterpret_cast<const uint32_t*>(esc), esc_words, m, N',1),
 ('my_e = v18s_lde(esc + (size_t)gw * 32 + lane);',
  'my_e = i2_escape_entry<ESC_COMPACT>(esc, esc_words, G, gw, lane);',2)]


def sha(s):return hashlib.sha256(s.encode()).hexdigest()


def generate():
    original,_,license_text=inputs()
    # Keep the complete original math/launch template; omit only the generic
    # instance dispatcher/router after it and add three fixed diagnostic exports.
    marker='\nint v18s_launch(int inst,'
    if original.count(marker)!=1:raise ValueError('dispatcher_anchor')
    base=original.split(marker,1)[0];changed=base;proof=[]
    for old,new,count in REPLACEMENTS:
        if changed.count(old)!=count:raise ValueError('delta_anchor:'+old)
        changed=changed.replace(old,new);proof.append({'old':old,'new':new,'occurrences':count})
    reverse=changed
    for old,new,count in reversed(REPLACEMENTS):
        if reverse.count(new)!=count:raise ValueError('reverse_anchor')
        reverse=reverse.replace(new,old)
    if reverse!=base:raise ValueError('non_sidecar_body_delta')
    anchor='// Escape entry:'
    if changed.count(anchor)!=1:raise ValueError('helper_anchor')
    changed=changed.replace(anchor,HELPER+'\n'+anchor)
    wrappers=[]
    for name,fmt,compact in [('fixed',1,'false'),('compact',1,'true'),('raw',0,'false')]:
        wrappers.append('extern "C" int i2_'+name+'_o8_launch(int64_t wp,int64_t x,int64_t out,int64_t esc,uint64_t words,int64_t t01,int64_t u01,int64_t stream,int query) {\n'
          '  return v18s_launch_t<'+str(fmt)+',1,1,2,0,0,256,8,8192,1024,1,8,2,1,0,'+compact+'>\n'
          '    (wp,x,out,esc,words,8,8192,1024,1,8,2,1,t01,u01,stream,query);\n}\n')
    license_comment='/* Derived from Nathen Fernandes v18 MIT source.\n'+license_text+'\n*/\n'
    code=license_comment+changed+'\n'+'\n'.join(wrappers)
    return code,{'original_template_sha256':TEMPLATE_SHA,'unchanged_body_reverse_sha256':sha(reverse),
                 'original_kept_body_sha256':sha(base),'reverse_bytes_equal':reverse==base,
                 'cuda_sha256':sha(code),'sidecar_helper_sha256':sha(HELPER),'only_replacements':proof,
                 'fixed_plan':{'m':8,'n':8192,'k':1024,'FMT':1,'MT':1,'RT':1,'ST':2,'RED':0,'WR':1,'WK':8,'KU':2,'S':1,'OPT':0},
                 'native_compiler_calls':0,'GPU_calls':0,'h200_qualification':False}


def main():
    p=argparse.ArgumentParser();p.add_argument('--emit',type=Path);a=p.parse_args()
    code,proof=generate()
    if a.emit:
        a.emit.mkdir(parents=True,exist_ok=False)
        (a.emit/'i2_o8.cu').write_text(code)
        (a.emit/'original_packer.py').write_text(packer_source())
        cpp=(HERE/'binding.cpp.in').read_text()
        if cpp.count('@@CUDA_SHA256@@')!=1:raise ValueError('binding_stamp_anchor')
        (a.emit/'binding.cpp').write_text(cpp.replace('@@CUDA_SHA256@@',proof['cuda_sha256']))
        (a.emit/'PATCH_PROOF.json').write_text(json.dumps(proof,indent=2)+'\n')
    else:print(json.dumps(proof,indent=2))


if __name__=='__main__':main()
