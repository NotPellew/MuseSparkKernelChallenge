"""Offline source and request conformance on the extracted judge image."""
import ast
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from setup import box,setup,require
from trace import analyze

def main(image_tree,prompts,positive,negative):
    e=box.parent; parent=e.parent/'B'
    expected=json.loads((box/'installed.json').read_bytes())
    for p in box.glob('*.py'):ast.parse(p.read_text(),filename=str(p))
    for p in box.glob('*.sh'):subprocess.run(['bash','-n',p],check=True)
    with tempfile.TemporaryDirectory(dir=os.environ['DEV_JOB_SCRATCH']) as tmp:
        for arm in ('A','B'):
            for mode in ('clean','trace'):
                key=f'{arm}-{mode}'
                actual=setup(image_tree,Path(tmp)/key,parent,arm,mode=='trace')
                require(expected[key]==actual,key)
    subprocess.run([sys.executable,'-B',box/'selftest.py',prompts],check=True)
    d=e/'evidence/smoke';d.mkdir(exist_ok=True)
    print('PHYSICAL_LOCAL_GRAPH',analyze(positive,d,'B',devices=1,smoke=True))
    try:analyze(negative,d,'B',devices=1,smoke=True)
    except ValueError as exc:print('EXPECTED_REJECTION immediate capture',exc)
    else:raise AssertionError('empty trace accepted')
    print('CHECKED stock/B clean and profiled bytes. B MD5',hashlib.md5((parent/'patch.diff').read_bytes()).hexdigest())

if __name__=='__main__':main(*sys.argv[1:])
