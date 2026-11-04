import json,hashlib,math
from pathlib import Path
P=Path('/home/yannic/Documents/Repos/MuseSparkKernelChallenge/serving/m0_20261104_realprobe/manifest')
man=json.loads((P/'PINNED_MANIFEST.json').read_text()); off=json.loads((P/'official_tree.json').read_text()); mirrors=json.loads((P/'mirror_trees.json').read_text()); plan=json.loads((P/'fetch_plan.json').read_text()); tm=json.loads((P/'tensor_map.json').read_text())['tensors']
o={x['path']:x for x in off['entries'] if x['type']=='file'}
assert off['sha']==man['official']['sha']
for f in man['files']:
 e=o[f['path']]; assert f['lfs_oid']==e['lfs']['oid'] and f['size']==e['size'] and f['xet_hash']==e['xetHash']
 for m in mirrors.values():
  e2=next(x for x in m['entries'] if x['path']==f['path']); assert e2['lfs']['oid']==f['lfs_oid'] and e2['size']==f['size'] and e2['xetHash']==f['xet_hash']
for name,f in man['small_official_files'].items():
 b=(P/'official'/name).read_bytes(); assert hashlib.sha1(b'blob %d\0'%len(b)+b).hexdigest()==f['git_oid']==o[name]['oid']
size={'U8':1,'BF16':2,'F8_E4M3':1,'F32':4}
assert len({i['id'] for i in plan['items']})==len(plan['items'])
for i in plan['items']:
 t=tm[i['tensor']]; assert t['file']==i['file'] and t['dtype']==i['dtype']
 per=(t['end']-t['start'])//t['shape'][0]
 if 'rows' in i:
  a,b=i['rows']; assert i['start']==t['start']+a*per and i['end']==t['start']+b*per and i['shape']==[b-a]+t['shape'][1:]
 else: assert i['start']==t['start'] and i['end']==t['end'] and i['shape']==t['shape']
 assert math.prod(i['shape'])*size[i['dtype']]==i['end']-i['start']
assert sum(i['end']-i['start'] for i in plan['items'])==plan['total_bytes']<35000000000
print('MANIFEST_AND_PLAN PASS',len(man['files']),'LFS files;',len(plan['items']),'items;',plan['total_bytes'],'B; small blob hashes and exact slices verified from retained listings, not authenticated live')
