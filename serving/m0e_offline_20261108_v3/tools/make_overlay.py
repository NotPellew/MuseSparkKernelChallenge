"""Build an offline overlay from the installed judge package; no install, fetch, or GPU work."""
import argparse, hashlib, json, os, shutil, subprocess
from pathlib import Path

def verify(root, manifest):
    for line in manifest.read_text().splitlines():
        md5,name=line.split(None,1); f=root/name
        if not f.is_file() or hashlib.md5(f.read_bytes()).hexdigest()!=md5: raise ValueError('overlay pin mismatch: '+name)
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--patch',type=Path,required=True); ap.add_argument('--out',type=Path,required=True); ap.add_argument('--expect-tree'); ap.add_argument('--record',type=Path,required=True); a=ap.parse_args()
    import sglang
    pkg=Path(sglang.__file__).resolve().parent
    v4=Path(__file__).resolve().parents[2]/'m0e_20261105_v4'
    # Installed source is the pinned base for every changed original; not a previous overlay.
    verify(pkg.parents[1],v4/'manifest/base_a55ab7d5.md5')
    if (pkg/'srt/layers/moe/muse_spark_wgs').exists() or (pkg/'srt/layers/moe/muse_spark_fast_moe.py').exists(): raise ValueError('installed package already patched')
    if a.out.exists(): raise ValueError('overlay output must be absent')
    (a.out/'python').mkdir(parents=True)
    shutil.copytree(pkg,a.out/'python/sglang',symlinks=True,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    subprocess.run(['git','apply','--whitespace=error-all',str(a.patch.resolve())],cwd=a.out,check=True,timeout=60)
    verify(a.out,v4/'manifest/tree_m0e.md5')
    a.record.write_text(json.dumps(dict(patch_md5=hashlib.md5(a.patch.read_bytes()).hexdigest(),verified_manifest='tree_m0e.md5',package=str(pkg),overlay=str(a.out)))+'\n')
if __name__=='__main__': main()
