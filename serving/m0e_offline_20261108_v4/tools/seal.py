"""Seal desk packet, with repository-root external pins and packet-relative inventory. No git or hardware action."""
import hashlib,json,subprocess
from pathlib import Path
P=Path(__file__).resolve().parents[1]; R=P.parents[1]
external=[
 'serving/m0e_20261105_v4/manifest/base_a55ab7d5.md5','serving/m0e_20261105_v4/manifest/tree_m0e.md5',
 'serving/m0e_20261105_v4/manifest/fetch_plan.json','serving/m0e_20261105_v4/tests/prove_device_code.py',
 'serving/release_m0d_20261104/patch.diff','serving/m0_20261103/box/m0_box.py',
 'serving/m0_20261104_realprobe/box/hfrange.py','serving/m0_20261104_realprobe/manifest/PINNED_MANIFEST.json',
 'serving/m0e_offline_20261108/PREREG.md','serving/m0e_offline_20261108/MD5SUMS','serving/m0e_offline_20261108/REVIEW_kimi.md',
 'serving/m0e_offline_20261108_v2/PREREG.md','serving/m0e_offline_20261108_v2/MD5SUMS','serving/m0e_offline_20261108_v2/REVIEW_opus.md',
 'serving/m0e_offline_20261108_v3/PREREG.md','serving/m0e_offline_20261108_v3/MD5SUMS','serving/m0e_offline_20261108_v3/REVIEW_opus.md',
 'h200/vmctl.sh','h200/spec/RUN_TEMPLATE.md','serving/tools/STAGES.md']
def md5(p):return hashlib.md5(p.read_bytes()).hexdigest()
def main():
 subprocess.run(['date','-u'],check=True)
 assert md5(P/'patch.diff')=='6afbe2f6bdd6579f4c71f4873abf3877'
 assert not list(P.rglob('__pycache__'))
 files=sorted(f for f in P.rglob('*') if f.is_file() and f.name not in ('MD5SUMS','PINS.md5','SEAL.json','DECISIONS.log'))
 # Runtime code, prerequisite rule, check inventories and external sources are pinned before loading any model.
 pins=sorted(set([str(f.relative_to(R)) for f in files if f.suffix in ('.py','.sh') or f.name in ('PREREG.md','patch.diff','fetch_plan.json')]+external))
 (P/'PINS.md5').write_text(''.join(md5(R/f)+'  '+f+'\n' for f in pins))
 files.append(P/'PINS.md5')
 (P/'MD5SUMS').write_text(''.join(md5(f)+'  '+str(f.relative_to(P))+'\n' for f in sorted(files)))
 seal={n:md5(P/n) for n in ('patch.diff','PREREG.md','PINS.md5','MD5SUMS')}
 (P/'SEAL.json').write_text(json.dumps(seal,indent=2)+'\n'); print(json.dumps(seal))
 subprocess.run(['md5sum','-c','--quiet',str(P/'PINS.md5')],cwd=R,check=True)
 subprocess.run(['md5sum','-c','--quiet','MD5SUMS'],cwd=P,check=True)
if __name__=='__main__': main()
