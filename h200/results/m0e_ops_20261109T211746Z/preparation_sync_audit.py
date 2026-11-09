"""Local preparation receipts only; never imports or executes session.py."""
from pathlib import Path
import hashlib,json,os,re,stat,subprocess
root=Path('/home/yannic/Documents/Repos/MuseSparkKernelChallenge')
os.chdir(root)
ops=Path(__file__).resolve().parent
packet=root/'serving/m0e_companion_20261109_v3'
now=subprocess.check_output(['date','-u','+%Y-%m-%dT%H:%M:%SZ'],text=True).strip()
def md5(p):return hashlib.md5(p.read_bytes()).hexdigest()
def lines(p):
 out=[]
 for line in p.read_text().splitlines():
  if not line:continue
  m=re.fullmatch(r'([0-9a-fA-F]{32}) [ *](.+)',line)
  assert m,(str(p),line)
  out.append((m.group(1),m.group(2)))
 return out
specs=[line.strip() for line in (packet/'box/operator/SYNC_FILES.txt').read_text().splitlines() if line.strip() and not line.lstrip().startswith('#')]
actual=set()
for name in specs:
 p=root/name
 for q in p.rglob('*') if p.is_dir() else [p]:
  if q.is_file() and '__pycache__' not in q.relative_to(root).parts:
   actual.add(str(q.relative_to(root)))
names=sorted(actual)
prior=(ops/'sync_files.txt').read_text().splitlines()
if names!=prior:
 print('SYNC_METADATA_EXPANSION_REFRESH',len(prior),'->',len(names),'ADDED',sorted(set(names)-set(prior)),'REMOVED',sorted(set(prior)-set(names)))
 (ops/'sync_files.txt').write_text(''.join(n+'\n' for n in names))
(ops/'local_sync_sha256.txt').write_text(''.join(hashlib.sha256((root/n).read_bytes()).hexdigest()+'  '+n+'\n' for n in names))
files=[];dirs={};missing=[]
for name in names:
 p=root/name;s=p.stat();mode=stat.S_IMODE(s.st_mode)
 files.append(dict(path=name,mode=oct(mode),uid=s.st_uid,gid=s.st_gid,other_read=bool(mode&4)))
 if not mode&4:missing.append(dict(path=name,kind='file',mode=oct(mode)))
 parent=p.parent
 while parent!=root:
  assert parent.is_relative_to(root)
  if str(parent.relative_to(root)) not in dirs:
   t=parent.stat();m=stat.S_IMODE(t.st_mode);key=str(parent.relative_to(root))
   dirs[key]=dict(path=key,mode=oct(m),uid=t.st_uid,gid=t.st_gid,other_read_and_search=(m&5)==5)
   if (m&5)!=5:missing.append(dict(path=key,kind='directory',mode=oct(m)))
  parent=parent.parent
(ops/'preparation_permissions.json').write_text(json.dumps(dict(checked_utc=now,scope='repo-relative ancestors, excluding repo root and ancestors above it',files=files,directories=[dirs[k] for k in sorted(dirs)],missing_permission=missing),indent=2)+'\n')
assert not missing,missing
pins=lines(packet/'PINS_m0e.md5')
assert all(n in actual for d,n in pins)
assert not any(n.startswith('h200/results/') for n in names)
companion=[str((packet/'companion'/n).relative_to(root)) for d,n in lines(packet/'manifest/companion_tests.md5')]
assert len(companion)==9 and sum(n.endswith('.py') for n in companion)==8
assert all(n in actual for n in companion)
for d,n in lines(packet/'manifest/companion_tests.md5'):assert md5(packet/'companion'/n)==d
sealed_digests={d for d,n in pins}|{d for d,n in lines(packet/'MD5SUMS_m0e')}
for p in (packet/'manifest').glob('*.md5'):
 sealed_digests.update(d for d,n in lines(p))
sealed_digests.update(d for d,n in lines(root/'serving/m0_20261104_realprobe/manifest/sglang_base_tree.md5'))
v16=root/'serving/m0e_20261109_v16'
for f,d in [('PREREG_m0e.md','d7eb8e2320302a198e324ac53503b805'),('PINS_m0e.md5','21a7e352b67796e80e12f47b5fbc2aad'),('MD5SUMS_m0e','d5d155e1bfc41c862d1add51d4cc367e')]:assert md5(v16/f)==d
for label,args,cwd in [('inherited_v16_pins',['md5sum','-c','--quiet',str(v16/'PINS_m0e.md5')],root),('inherited_v16_contents',['md5sum','-c','--quiet','MD5SUMS_m0e'],v16)]:
 r=subprocess.run(args,cwd=cwd,capture_output=True,text=True,timeout=60)
 (ops/(label+'.preparation.stdout')).write_text(r.stdout);(ops/(label+'.preparation.stderr')).write_text(r.stderr)
 assert r.returncode==0,(label,r.returncode,r.stdout,r.stderr)
upstream={d for d,n in lines(v16/'PINS_m0e.md5')}|{d for d,n in lines(v16/'MD5SUMS_m0e')}
manifest=root/'serving/m0_20261104_realprobe/manifest/PINNED_MANIFEST.json'
assert any(n==str(manifest.relative_to(root)) and d==md5(manifest) for d,n in lines(v16/'PINS_m0e.md5'))
small=json.loads(manifest.read_text())['small_official_files']
for name,entry in small.items():
 p=manifest.parent/'official'/name
 assert md5(p)==entry['md5']
 upstream.add(entry['md5'])
prefix=str(packet.relative_to(root))+'/'
external=[n for n in names if not n.startswith(prefix)]
outside=[n for n in external if md5(root/n) not in sealed_digests]
covered=[n for n in outside if md5(root/n) in upstream]
remaining=[n for n in outside if n not in covered]
packet_sealed_names={n for d,n in pins}|{prefix+n for d,n in lines(packet/'MD5SUMS_m0e')}|{prefix+'PINS_m0e.md5',prefix+'MD5SUMS_m0e'}
metadata=[n for n in names if n.startswith(prefix) and n not in packet_sealed_names]
audit=dict(checked_utc=now,independent_expansion_verified=True,all_PINS_inputs_in_sync=True,file_count=len(names),packet_file_count=len(names)-len(external),dependency_file_count=len(external),main_results_in_sync=[],companion_payload_files=companion,outside_current_packet_sealed_coverage=outside,covered_only_by_verified_v16_seals_or_its_PINNED_MANIFEST=covered,outside_current_and_inherited_seals=remaining,unsealed_packet_metadata_files=metadata,note='Coverage checks current packet and its inherited v16/realprobe pin closure; all sync bytes have local SHA256 hashes. Prescribed broad sync includes unused inherited files. No unrelated historic packet seal is asserted.')
(ops/'sync_scope_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
expansion=dict(checked_utc=now,specs=specs,file_count=len(names),companion_files=companion,main_results_in_sync=[],bytes=sum((root/n).stat().st_size for n in names))
(ops/'sync_expansion.json').write_text(json.dumps(expansion,indent=2)+'\n')
print('SYNC_EXACT',len(names),'PACKET',audit['packet_file_count'],'DEPENDENCIES',len(external),'COMPANION',len(companion),'MAIN_RESULTS_EXCLUDED',True)
print('PERMISSIONS_FILES',len(files),'DIRECTORIES',len(dirs),'MISSING',len(missing))
print('DEPENDENCIES_OUTSIDE_CURRENT',len(outside),'COVERED_BY_INHERITED',len(covered),'OUTSIDE_BOTH',len(remaining))
for n in remaining:print('OUTSIDE_SEALS',n)
