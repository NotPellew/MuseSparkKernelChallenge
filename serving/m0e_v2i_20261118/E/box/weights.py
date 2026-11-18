"""Validate the sealed LFS SHA-256 or the original small-file Git blob digest."""
import hashlib
import json
from pathlib import Path
import sys

from setup import box,require

def check(root, inventory):
    total=0
    for side in ('target','draft'):
        folder=root/side
        expected=inventory[side]
        # An extra config, tokenizer or weight file could change the loader.
        require({p.name for p in folder.iterdir() if p.is_file()}==set(expected),('model inventory',side))
        for name,meta in expected.items():
            p=folder/name
            n=p.stat().st_size
            require(n==meta['bytes'],('weight size',side,name))
            digest=hashlib.sha256() if meta['sha256'] else hashlib.sha1(f'blob {n}\0'.encode())
            with p.open('rb') as f:
                for block in iter(lambda:f.read(8<<20),b''):
                    digest.update(block)
            require(digest.hexdigest()==(meta['sha256'] or meta['git']),('weight digest',side,name))
            total+=n
    return total

if __name__=='__main__':
    print('VERIFIED_BYTES',check(Path(sys.argv[1]),json.loads((box/'weights.json').read_text())))
