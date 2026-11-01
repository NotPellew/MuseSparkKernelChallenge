#!/usr/bin/env python3
"""Root-only future CPU disassembly of the original measured B binary.

No CUDA import, GPU launch, build, timing, contact rerun, or source rewrite.
Extraction success is not a causal isolation verdict. Import uses stdlib only.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
BINARY_SHA256 = '873a6c9e4bee274ded0303390ac4a3fc828f09c4b1f4e769f3502cf14841d468'
BINARY_BYTES = 2385168
CAP_SECONDS = 90
FUNCTION = re.compile(r'^\s*Function\s*:\s*(\S+)')
NAME = re.compile(r'pair_kernelILi(\d+)ELi(\d+)ELi(\d+)E|pair_kernel<\s*(\d+),\s*(\d+),\s*(\d+)\s*>')
INS = re.compile(r'^\s*/\*[0-9a-f]+\*/\s+(@!?U?P[0-9T]\s+)?([A-Z][A-Z0-9_]*(?:\.[A-Za-z0-9_]+)*)\b')
STAMP = re.compile(r'^(@!?U?P[0-9T] )?(?:MOV|IMAD\.MOV\.U32) R\d+, (?:RZ, RZ, )?0x([0-9a-f]+) ;$')
WANTED = {'A': (1, 1, 0), 'T': (1, 1, 1), 'B': (1, 2, 0)}
ISO = ('HMMA', 'LDSM', 'LDS', 'LDG', 'STG', 'STS', 'BAR')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1<<20), b''):
            h.update(block)
    return h.hexdigest()


def write(path, value):
    with Path(path).open('x') as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())


def verify(seal):
    p = HERE/'MANIFEST.json'
    if hashlib.md5(p.read_bytes()).hexdigest()!=seal:
        raise ValueError('manifest seal mismatch')
    m = json.loads(p.read_text())
    if set(m)!={'files'} or set(m['files'])!={'probe.py', 'test_cpu.py', 'RUN.sh', 'PREREG.md'}:
        raise ValueError('closure schema')
    for name, want in m['files'].items():
        p = HERE/name
        if p.is_symlink() or sha(p)!=want:
            raise ValueError('source drift '+name)


def identity(path):
    p = Path(path).resolve(strict=True)
    st = p.stat()
    if not p.is_file() or st.st_size!=BINARY_BYTES or sha(p)!=BINARY_SHA256:
        raise ValueError('requires exact original B0783 binary')
    return {'path':str(p), 'bytes':st.st_size, 'sha256':BINARY_SHA256,
            'device':st.st_dev, 'inode':st.st_ino}


def parse(raw):
    """Keep complete raw functions, exact operands/predicates, and counts.

    Strip only /* address/encoding */ blocks and whitespace for comparisons.
    Never rewrite operands, control flow, or immediate values to force a twin.
    """
    functions = {}
    current = None
    for line in raw.splitlines():
        match = FUNCTION.match(line)
        if match:
            name = match.group(1)
            params = NAME.search(name)
            current = None
            if params:
                key = tuple(int(x) for x in params.groups() if x is not None)
                if key in functions:
                    raise ValueError('duplicate template function: '+str(key))
                current = functions[key] = {'symbol':name, 'raw':[], 'instructions':[], 'histogram':{}}
        if current is not None:
            current['raw'].append(line)
            ins = INS.match(line)
            if ins:
                text = re.sub(r'\s+', ' ', re.sub(r'/\*.*?\*/', '', line)).strip()
                current['instructions'].append(text)
                opcode = ins.group(2).split('.')[0]
                h = current['histogram']
                h[opcode] = h.get(opcode, 0)+1
    out = {}
    for arm, key in WANTED.items():
        if key not in functions or not functions[key]['instructions']:
            raise ValueError('missing/nonparsed NB1 symbol '+arm)
        out[arm] = functions[key]
    return out


def observations(arms):
    a, t, b = (arms[k] for k in ('A','T','B'))
    aa, tt = a['instructions'], t['instructions']
    diffs = [{'index':i, 'A':x, 'T':y} for i,(x,y) in enumerate(zip(aa,tt)) if x!=y]
    stamp_only = False
    if len(aa)==len(tt) and len(diffs)==1:
        x, y = STAMP.fullmatch(diffs[0]['A']), STAMP.fullmatch(diffs[0]['T'])
        stamp_only = bool(x and y and x.group(1)==y.group(1) and
                          int(x.group(2),16)^int(y.group(2),16)==1)
    # Full lines are retained for independent manual interpretation; these are
    # necessary observations only, never a sufficient causal-isolation verdict.
    ah, bh = a['histogram'], b['histogram']
    return {'mechanism_status':'UNREVIEWED', 'A_T_single_stamp_xor1':stamp_only,
            'A_instruction_count':len(aa), 'T_instruction_count':len(tt),
            'A_T_differences':diffs,
            'A_B_equal_counts':{k:ah.get(k,0)==bh.get(k,0) for k in ISO},
            'A_minus_B_counts':{k:ah.get(k,0)-bh.get(k,0) for k in
                sorted(set(ah)|set(bh))},
            'warning':'Histogram equality is insufficient; operand/schedule/full-listing independent review still required.'}


def extract(binary, out):
    before = identity(binary)
    exe = shutil.which('cuobjdump')
    if exe is None:
        raise ValueError('cuobjdump unavailable')
    tool = Path(exe).resolve(strict=True)
    tool_sha = sha(tool)
    with (out/'tool_version.log').open('x') as f:
        p = subprocess.run([str(tool),'--version'],stdout=f,stderr=subprocess.STDOUT,timeout=10)
    if p.returncode:
        raise ValueError('cuobjdump version failed')
    argv = [str(tool),'--dump-sass',before['path']]
    write(out/'argv.json',argv)
    with (out/'raw.sass').open('x') as f, (out/'stderr.log').open('x') as err:
        p = subprocess.run(argv,stdout=f,stderr=err,timeout=60)
    if p.returncode:
        raise ValueError('cuobjdump dump failed rc='+str(p.returncode))
    if (out/'raw.sass').stat().st_size>32*(1<<20):
        raise ValueError('dump exceeds 32MiB parser cap')
    raw = (out/'raw.sass').read_text()
    arms = parse(raw)
    for arm, rows in arms.items():
        (out/(arm+'_raw.txt')).write_text('\n'.join(rows['raw'])+'\n')
        (out/(arm+'_normalized.txt')).write_text('\n'.join(rows['instructions'])+'\n')
    after = identity(binary)
    if before!=after or sha(tool)!=tool_sha:
        raise ValueError('binary/tool changed during extraction')
    write(out/'observations.json',observations(arms))
    return {'binary':before, 'tool':str(tool), 'tool_sha256':tool_sha,
            'raw_sass_sha256':sha(out/'raw.sass'),
            'functions':{k:{'symbol':v['symbol'],'instructions':len(v['instructions']),
                              'histogram':v['histogram']} for k,v in arms.items()},
            'mechanism_status':'UNREVIEWED'}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--seal',required=True)
    p.add_argument('--binary',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path)
    a = p.parse_args(argv)
    verify(a.seal)
    if os.environ.get('ATTENTION_B_SASS_RELEASE')!=a.seal:
        raise ValueError('root release environment missing')
    out = a.out.resolve()
    base = REPO/'h200/results'
    if out==base or not out.is_relative_to(base) or out.exists():
        raise ValueError('requires fresh h200/results child')
    out.mkdir()
    for var,name in (('TMPDIR','tmp'),('CUDA_CACHE_PATH','cuda'),('TORCH_EXTENSIONS_DIR','torch')):
        d = out/'cache'/name
        d.mkdir(parents=True)
        os.environ[var] = str(d)
    os.environ['MAX_JOBS']='1'
    result = {'status':'INVALID','seal':a.seal,'kind':'CPU_DISASSEMBLY_ONLY',
              'timing_ready':False,'gpu_executed':False}
    try:
        result['extraction'] = extract(a.binary,out)
        verify(a.seal)
        result['status']='RAW_SASS_EXTRACTED'
    except Exception as exc:
        result['reason']=type(exc).__name__+': '+str(exc)
    write(out/'outcome.json',result)
    print('ATTENTION_B_SASS',result['status'],flush=True)
    return 0 if result['status']=='RAW_SASS_EXTRACTED' else 3


if __name__=='__main__':
    sys.exit(main())
