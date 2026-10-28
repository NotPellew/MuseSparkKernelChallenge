#!/usr/bin/env python3
"""Bind lab verdicts to current bytes; never freezes or invokes the judge."""
import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent

def measured(name, prefix='ab'):
    folder = HERE / 'results' / f'{prefix}_{name}'
    doc = json.loads((folder / 'ab.json').read_text())
    for key, path in [('base_md5', HERE / 'cand_base.py'),
                      ('candidate_md5', HERE / f'cand_{name}.py')]:
        if doc['meta'][key] != hashlib.md5(path.read_bytes()).hexdigest():
            raise ValueError(f'{folder}: stale {key}')
    if len(doc['blocks']) < 5 or len(doc['aa']['blocks']) < 5:
        raise ValueError(f'{folder}: incomplete independent blocks')
    return json.loads((folder / 'verdict.json').read_text())

def full(name):
    r = measured(name, 'full')
    loads = json.loads((HERE / 'results' / f'full_{name}' / 'load_verdict.json').read_text())
    if len(loads['shapes']) != 6 or loads['verdict'] != 'REAL WIN' or loads['regressions'] or r['regressions']:
        raise ValueError(f'full {name}: no six-load REAL WIN without scored/nearby regression')

if __name__ == '__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['select','full']);ap.add_argument('names',nargs='+')
    a=ap.parse_args()
    if a.mode=='full':
        for name in a.names:full(name)
    else:
        rows=[]
        for name in a.names:
            try:r=measured(name)
            except (FileNotFoundError, ValueError, KeyError):continue
            if r['verdict']=='REAL WIN' and not r['regressions']:rows.append((r['geo'],name))
        if rows:print(min(rows)[1])
