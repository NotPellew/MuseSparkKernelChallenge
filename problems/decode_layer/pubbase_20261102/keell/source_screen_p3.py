"""Exact Python-delta and emitted WGS-variant synchronization checks. No GPU."""
import ast, pathlib, hashlib, json, difflib, re
root=pathlib.Path(__file__).resolve().parent
p=root/'cand_keell_p3.py';base=root/'cand_keell_p2.py'
s=p.read_text();bs=base.read_text();tree=ast.parse(s);bt=ast.parse(bs)
replayed=bs
for ch in json.loads((root/'P3_CHANGES.json').read_text()):
 assert replayed.count(ch['old'])==ch['occurrences'],ch['label']
 replayed=replayed.replace(ch['old'],ch['new'])
assert replayed==s,'change log does not reproduce p3'
gcode=(root/'make_keell_p3.py').read_text().replace("dest=root/'cand_keell_p3.py'","dest=root/'p3_local_tmp'/'reproduced_cand_keell_p3.py'").replace("root/'P3_CHANGES.json'","root/'p3_local_tmp'/'reproduced_changes.json'").replace("root/'cand_keell_p3.diff'","root/'p3_local_tmp'/'reproduced.diff'")
exec(compile(gcode,str(root/'make_keell_p3.py'),'exec'),{'__file__':str(root/'make_keell_p3.py')})
assert (root/'p3_local_tmp'/'reproduced_cand_keell_p3.py').read_bytes()==p.read_bytes(),'generator differs'

changed=[]
for x,y in zip(tree.body,bt.body,strict=True):
 if ast.dump(x)!=ast.dump(y):
  assert isinstance(x,ast.Assign) and isinstance(y,ast.Assign)
  assert ast.dump(x.targets[0])==ast.dump(y.targets[0])
  assert isinstance(x.value,ast.Constant) and isinstance(y.value,ast.Constant) and isinstance(x.value.value,str)
  changed.append(x.targets[0].id)
assert changed==['ATT7_CUDA_SRC','MOE_CUDA_SRC','bfp_TMA_SRC','bfp_SK2_SRC'],changed
moe=next(n.value.value for n in tree.body if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id=='MOE_CUDA_SRC')
assert 'n < 4000000' not in moe
assert moe.count('while (ld_acquire(cp) < target)')==2
assert moe.count('fence.proxy.async.global;')==3
assert 'else if (lane == 0) {\n        mbar_arrive1(S.bars + BW_E + ws)' not in moe
assert 'grid <= (int64_t)nsm * occ' in moe
assert 'cfg.numAttrs = na' in moe and 'attrs[na++].val.cooperative = 1' in moe
assert 'attrs[na++].val.programmaticStreamSerializationAllowed = 1' in moe
assert 'moe_fused<true><<<' not in moe and 'moe_fused<false><<<' not in moe
rows=[]
for f in sorted((root/'p3_sources').glob('moe*.cu')):
 text=f.read_text()
 for needle in ['every xA writer','every xB writer (direct and split finish)','acquired xA/xB publication -> TMA','all lanes\' code/scale reads precede slot reuse','while (ld_acquire(cp) < target)','grid <= (int64_t)nsm * occ','attrs[na++].val.cooperative = 1','attrs[na++].val.programmaticStreamSerializationAllowed = 1']:
  assert needle in text,(f.name,needle)
 assert 'n < 4000000' not in text
 rows.append(dict(variant=f.stem,source_sha256=hashlib.sha256(f.read_bytes()).hexdigest(),four_wgs_repairs_present=True))
assert {r['variant'] for r in rows}=={'moe_sc6','moe_b4_sc6','moe_b4_plain','moe_sc6_off','moe_b4_sc6_off'}
# Every real source-diff hunk, with stable p2/p3 source locations.
hunks=[]
for l in difflib.unified_diff(bs.splitlines(),s.splitlines()):
 if l.startswith('@@'):hunks.append(l)
fixed={}
for name,expected in [('cand_keell_orig.py','1ff2d8c440ec271a895829f537bb8c83'),('cand_keell_p.py','7cefa8b318834f2822643cec5d549f72'),('cand_keell_p2.py','9d218a411f2c55f4914443be2d1aa5a2')]:
 got=hashlib.md5((root/name).read_bytes()).hexdigest();assert got==expected,(name,got);fixed[name]=got
out=dict(verdict='PASS',candidate_md5=hashlib.md5(p.read_bytes()).hexdigest(),source_bytes=p.stat().st_size,ast=True,changed_python_constants=changed,python_logic_unchanged=True,generator_reproduction=True,change_log_reproduction=True,emitted_wgs_variants=rows,diff_hunks=hunks,prior_sources_unchanged=fixed,gpu_launches=0)
(root/'P3_SOURCE_SCREEN.json').write_text(json.dumps(out,indent=2)+'\n')
print('Source/delta PASS:',len(rows),'emitted WGS variants; four CUDA constants only')
