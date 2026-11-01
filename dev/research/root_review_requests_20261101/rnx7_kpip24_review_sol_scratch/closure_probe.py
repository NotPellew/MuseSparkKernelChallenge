import hashlib, json, pathlib, sys
ROOT = pathlib.Path.cwd()
S = ROOT / 'dev/research/root_review_requests_20261101/rnx7_kpip24_review_sol_scratch'
pins = {
 'dev/research/portable_jobs_2026-10-31/j1b_v7/MD5SUMS':'43005ef74e290830cbb9b4b9ec50cf7f',
 'dev/research/portable_jobs_2026-10-31/j3_cold_v7/MD5SUMS':'5ac445c045daa44a34a0a71940201d68',
 'dev/research/kperm3_imad_prof_2026-10-31/v2_4/MD5SUMS':'a029b7796a5e175a917375fa5d2bd08b',
}
more = ['dev/research/portable_jobs_2026-10-31/j1b_v6/MD5SUMS',
 'dev/research/portable_jobs_2026-10-31/j3_cold_v6/MD5SUMS',
 'dev/research/h200_explore_2026-10-31/xp1_warm_v2/xp1_warm_launcher.py',
 'problems/decode_layer/stack/stack10r/cand_stack10rnx6w.py',
 'problems/decode_layer/stack/stack10r/cand_stack10rnx6.py']
files, manifests, errors = {}, {}, []
def add(p):
 p = p.resolve()
 rel = str(p.relative_to(ROOT))
 if rel in files: return
 data=p.read_bytes()
 files[rel]={'md5': hashlib.md5(data).hexdigest(), 'sha256': hashlib.sha256(data).hexdigest(), 'size':len(data)}
 if p.name == 'MD5SUMS':
  rows=data.decode().splitlines()
  manifests[rel]=len(rows)
  for row in rows:
   want, name = row.split(maxsplit=1)
   q=(p.parent/name.lstrip('*')).resolve()
   add(q)
   got=files[str(q.relative_to(ROOT))]['md5']
   if got != want: errors.append([rel,str(q.relative_to(ROOT)),want,got])
for rel in [*pins,*more]: add(ROOT/rel)
for rel,want in pins.items():
 if files[rel]['md5'] != want: errors.append([rel,want,files[rel]['md5']])
result={'files':files,'manifest_counts':manifests,'errors':errors}
phase=sys.argv[1]
if phase!='before':
 old=json.loads((S/'closure_before.json').read_text())
 result['changed_from_before']=[p for p in set(files)|set(old['files']) if files.get(p)!=old['files'].get(p)]
 assert not result['changed_from_before'], result['changed_from_before']
(S/f'closure_{phase}.json').write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
print(json.dumps({'phase':phase,'files':len(files),'manifests':manifests,'errors':errors},sort_keys=True))
assert not errors
