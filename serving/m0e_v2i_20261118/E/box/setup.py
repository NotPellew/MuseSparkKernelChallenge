"""Verify and materialize the selected arm in its private container."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from instrument import annotate

box = Path(__file__).resolve().parent
def require(ok, why):
    if not ok:
        raise ValueError(why)
def setup(image_tree, tree, parent, arm, trace):
    image_tree,tree,parent=map(Path,(image_tree,tree,parent))
    def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None
    original=json.loads((box/'original.json').read_text())
    require(all(sha(image_tree/k)==v for k,v in original.items()),"image sources differ")
    if image_tree.resolve() != tree.resolve():
        tree.mkdir()
        shutil.copytree(image_tree/'python',tree/'python',symlinks=True)
    patch=parent/'patch.diff'
    require(hashlib.md5(patch.read_bytes()).hexdigest()=='8f97133774f5acf97cd6e2a034392291',"wrong B")
    require(arm in ('A','A2','B'),arm)
    if arm=='B':
        subprocess.run(['patch','--batch','--forward','--fuzz=0','-p1','-i',str(patch.resolve())],cwd=tree,check=True)
        for line in (parent/'evidence/tree.md5').read_text().splitlines():
            digest,name=line.split('  ',1)
            require(hashlib.md5((tree/name).read_bytes()).hexdigest()==digest,name)
    else:
        require(all(sha(tree/k)==v for k,v in original.items()),"dirty stock tree")
    if trace:
        annotate(tree,arm)
    return {p:sha(tree/p) for p in original}
if __name__=="__main__":
    manifest=setup('/sgl-workspace/sglang','/sgl-workspace/sglang','/parent',sys.argv[1],sys.argv[2]=='trace')
    arm='B' if sys.argv[1]=='B' else 'A'
    mode='trace' if sys.argv[2]=='trace' else 'clean'
    require(manifest==json.loads((box/'installed.json').read_bytes())[f'{arm}-{mode}'],'installed source digests')
    Path('/out/sources.json').write_text(json.dumps(manifest,indent=2))
