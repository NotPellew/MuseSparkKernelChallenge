#!/usr/bin/env python3
"""CPU-only protocol arithmetic, provenance and gate rejection checks. No GPU."""
import ast
import hashlib
import json
from pathlib import Path
import re
import tempfile
import qualify

HERE=Path(__file__).resolve().parent
BASE=HERE.parent/'rebase/cand_vj_hard3.py'

def cuda(s):
    return next(ast.literal_eval(n.value) for n in ast.parse(s).body
                if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='CUDA_SRC' for t in n.targets))

def main():
    base=BASE.read_text()
    assert hashlib.md5(base.encode()).hexdigest()=='8c222e4322b21dd8276caeada0aea432'
    # Exact original fence statements remain, in order, not merely a call count.
    fences=lambda s:[line.strip() for line in cuda(s).splitlines()
                     if re.search(r'\bfence|\bgpu_fence\(',line) and not line.strip().startswith('//')]
    expected=fences(base)
    license=base[base.index('# Apache License, Version 2.0'):base.index('import ')]
    manifest={}
    for name in ('base','ring4','ring6','ready','last','fin4','gatepre','finwarm','dist8','dist8s','st4','st6'):
        path=HERE/f'cand_{name}.py';s=path.read_text();ast.parse(s)
        assert s.startswith('# okc: problem=muse_attention_decode\n')
        assert license in s
        assert fences(s)==expected,(name,'fence drift')
        manifest[name]={'md5':hashlib.md5(s.encode()).hexdigest(),'original_fence_statements':len(expected)}
    print('PASS source pin, Apache header, exact fence statement sequence',flush=True)
    # Exhaust actual sliding-window key counts and supported split range. Every
    # publishing split is awaited, every awaited split is nonempty, split 0 lives.
    for keys in range(1,2056):
        for splits in range(1,1025):
            chunk=((keys+63)//64+splits-1)//splits*64
            active=(keys+chunk-1)//chunk
            assert 1<=active<=splits
            assert (active-1)*chunk<keys<=active*chunk
    # Enumerate request slices at the flag-cap boundary: no flags alias counters
    # or parity storage, including padding for empty splits.
    for splits in range(1,1025):
        reqs=4096//splits
        assert 4096+(reqs-1)*splits+splits-1<8192
        reqs64=2048//splits
        assert (reqs64-1)*splits+splits-1<2048
    # fin_nc1 mapping: GP=4 changes independent pass scheduling only.
    for length,nt in [(1,128),(8,256),(8,512)]:
        passes=length*16//(nt//8)
        def rows(group):
            return sorted((p0+u)*(nt//8)+(tid//8)
                          for p0 in range(0,passes,group) for u in range(group)
                          for tid in range(0,nt,8))
        assert rows(min(2,passes))==rows(min(4,passes))==list(range(length*16))
    print('PASS active-split arithmetic, flag bounds, finalizer row coverage',flush=True)
    # Gate rejects stale source and full-load/nearby regressions. Synthetic data
    # exercises the selection guard only; it is explicitly not performance data.
    with tempfile.TemporaryDirectory(prefix='qualification_test_',dir=HERE/'results') as td:
        root=Path(td);qualify.HERE=root
        (root/'cand_base.py').write_text('base');(root/'cand_x.py').write_text('candidate')
        folder=root/'results/full_x';folder.mkdir(parents=True)
        meta={'base_md5':hashlib.md5(b'base').hexdigest(),'candidate_md5':hashlib.md5(b'candidate').hexdigest()}
        (folder/'ab.json').write_text(json.dumps({'meta':meta,'blocks':[{}]*5,'aa':{'blocks':[{}]*5}}))
        verdict={'verdict':'REAL WIN','regressions':[],'shapes':{str(i):{} for i in range(6)}}
        for file in ('verdict.json','load_verdict.json'):(folder/file).write_text(json.dumps(verdict))
        qualify.full('x')
        def rejected():
            try:qualify.full('x')
            except ValueError:return
            raise AssertionError('qualification accepted invalid evidence')
        for file in ('verdict.json','load_verdict.json'):
            (folder/file).write_text(json.dumps(dict(verdict,regressions=['shape'])));rejected()
            (folder/file).write_text(json.dumps(verdict))
        (folder/'load_verdict.json').write_text(json.dumps(dict(verdict,verdict='NOISE')));rejected()
        (folder/'load_verdict.json').write_text(json.dumps(verdict))
        (root/'cand_x.py').write_text('changed');rejected()
    print('PASS stale-source, nearby-regression, load-regression and NOISE rejection',flush=True)
    (HERE/'results/offline_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print('OFFLINE_ONLY: no runtime correctness or timing verdict',flush=True)

if __name__=='__main__':main()
