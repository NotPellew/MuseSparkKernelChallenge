import os, sys, json, time, stat, copy, importlib.util, pathlib, contextlib, io
from unittest.mock import patch
P=pathlib.Path
ROOT=P(os.environ['DEV_JOB_SCRATCH'])/'repo'
ART=P(os.environ['DEV_JOB_ARTIFACTS'])
PK=ROOT/'serving/m0e_20261105_v8'
def load(name,p):
 s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
G=load('guard',PK/'box/idle_guard.py')
F=load('f3',PK/'tests/fixtures_scorer.py'); H=load('f2',PK/'tests/fixtures_stage2b.py')
OUT=[]
def result(name,**kw):
 d=dict(case=name,**kw);OUT.append(d);print(json.dumps(d),flush=True)
def world(name):
 d=ART/'guard_attacks'/name;d.mkdir(parents=True)
 flag=d/'FLAG';res=d/'res';res.mkdir();bt=d/'stat';bt.write_text('btime 1000\n');G.FLAG=str(flag);G.PROC_STAT=str(bt)
 return d,flag,res
def stale(flag):
 flag.write_text('old');os.utime(flag,(500,500))
# Execute exact copied functions under the real directory lock. Each wrapper injects one competing filesystem
# operation at a syscall boundary; it does not replace the return value or skip the production check.
d,f,r=world('quarantine_after_check');stale(f);old_lstat=os.lstat;old_unlink=os.unlink
victim=d/'victim';victim.write_text('another owner');vfd=os.open(victim,os.O_RDONLY);vino=os.fstat(vfd).st_ino
def ls(p,*a,**kw):
 s=old_lstat(p,*a,**kw)
 if '.m0e8-stale-' in str(p):
  old_unlink(p);os.rename(victim,p)
 return s
lk=G.lock()
with patch.object(G.os,'lstat',ls): why=G.stale_flag(str(r))
os.close(lk)
result('quarantine_swapped_after_checked_lstat',return_message=why,victim_inode=vino,victim_nlink=os.fstat(vfd).st_nlink,log_claims=json.loads((r/G.STALE).read_text())['ino'])
os.close(vfd)

d,f,r=world('quarantine_before_rename');stale(f);old_lex=os.path.lexists
vfd_holder=[]
def lex(p):
 b=old_lex(p)
 if '.m0e8-stale-' in str(p) and not b:
  P(p).write_text('another owner');vfd_holder.append(os.open(p,os.O_RDONLY))
 return b
lk=G.lock()
with patch.object(G.os.path,'lexists',lex): why=G.stale_flag(str(r))
os.close(lk)
result('quarantine_created_after_existence_check',return_message=why,victim_nlink=os.fstat(vfd_holder[0]).st_nlink)
os.close(vfd_holder[0])

d,f,r=world('putback_directory');stale(f);real_step=G.step;holder=[];before={}
def step(n):
 if n=='stale_checked':f.unlink();f.mkdir();before['moved_inode']=f.stat().st_ino
def lex(p):
 b=old_lex(p)
 if str(p)==str(f) and not b:
  f.mkdir();holder.append(os.open(f,os.O_RDONLY|os.O_DIRECTORY));before['victim_inode']=os.fstat(holder[0]).st_ino
 return b
lk=G.lock()
with patch.object(G,'step',step),patch.object(G.os.path,'lexists',lex): why=G.stale_flag(str(r))
os.close(lk)
result('putback_overwrites_new_empty_directory',return_message=why,**before,path_inode=f.stat().st_ino,victim_nlink=os.fstat(holder[0]).st_nlink)
os.close(holder[0])

d,f,r=world('release_r6_control');f.write_text('ours');ino=f.stat().st_ino
v=d/'victim';v.write_text('other');fd=os.open(v,os.O_RDONLY)
def ls(p,*a,**kw):
 s=old_lstat(p,*a,**kw)
 if str(p)==str(f):old_unlink(f);os.rename(v,f)
 return s
lk=G.lock()
with patch.object(G.os,'lstat',ls): gone,why=G.remove_if_ours(f.stat().st_dev,ino)
os.close(lk);result('accepted_R6_release_control',removed=gone,message=why,victim_nlink=os.fstat(fd).st_nlink);os.close(fd)

d,f,r=world('forward_clock_R8');f.write_text('live this-boot owner');fd=os.open(f,os.O_RDONLY);os.utime(f,(500,500));lk=G.lock();why=G.stale_flag(str(r));os.close(lk)
result('R8_live_owner_old_wall_mtime',return_message=why,live_owner_pid=os.getpid(),owner_fd_nlink=os.fstat(fd).st_nlink);os.close(fd)

d,f,r=world('sequential_guards_inode_reuse');G.EVERY=120.0;G.CHECK=0.1
with contextlib.redirect_stdout(io.StringIO()):
 rcA=G.start(str(r),int(time.time())+60,os.getpid());recA=json.loads((r/G.RECORD).read_text());G.release(str(r))
 reused=False;trials=0;rc_old=None
 for i in range(150):
  bres=d/f'b{i}';bres.mkdir();rcB=G.start(str(bres),int(time.time())+60,os.getpid());trials+=1
  if f.stat().st_ino==recA['ino']:
   reused=True;rc_old=G.release(str(r));G.release(str(bres));break
  G.release(str(bres))
  try:
   while os.waitpid(-1,os.WNOHANG)[0]:pass
  except ChildProcessError:pass
result('two_cooperating_guards_old_release_after_inode_reuse',a_start=rcA,b_start=rcB,trials=trials,reused=reused,old_release_rc=rc_old,flag_present=f.exists())

def s3(name,fn=None,post=None):
 d=ART/'score_attacks'/name;d.mkdir(parents=True);w,a,b=F.warm_record(),F.part_a_items(),F.part_b_items();kw={}
 if fn:fn(w,a,b,kw)
 with contextlib.redirect_stdout(io.StringIO()):
  F.write(d,w,a,b,**kw)
  if post:post(d)
  rc=F.S.final(d)
 s=json.loads((d/'summary.json').read_text());result(name,exit=rc,verdict=s['verdict'],findings=s['findings'])
def s2(name,fn=None,post=None):
 d=ART/'score_attacks'/name;d.mkdir(parents=True);dd,w=H.build(d)
 if fn:fn(w)
 H.write(dd,w)
 if post:post(d)
 with contextlib.redirect_stdout(io.StringIO()):rc=H.S.final(d)
 s=json.loads((dd/'score.json').read_text());result(name,exit=rc,verdict=s['verdict'],findings=s['findings'])
s3('hook_T_boolean',lambda w,a,b,k:b[F.B[0]]['hook']['forwards'][0].update(T=True))
s3('memory_boolean',lambda w,a,b,k:b[F.B[0]].update(memory=dict(max_allocated=True,max_reserved=True,allocated_end=False)))
s3('items_done_mapping',lambda w,a,b,k:k.update(b_stage={'items_done':{t:False for t in b}}))
s3('warm_built_invalid_list',lambda w,a,b,k:w.update(built=[None,{}]))
s3('phase_times_empty_negative',lambda w,a,b,k:b[F.B[0]].update(phases=dict(inverse_s=[],reference_s=[-1])))
s2('client_rc_boolean',lambda w:w['arms']['patched']['rec']['clients']['c1'].update(rc=False))
s2('overlay_count_boolean',lambda w:w['overlay'].update(compare_error_count=False))
s2('so_digest_null',lambda w:(w['overlay']['so_image'].update({next(iter(H.SO)):None}),w['overlay']['so_overlay'].update({next(iter(H.SO)):None}),[x.update(md5=None) for ar in w['arms'].values() for x in ar['rec']['proof']['mapped_package_files']]))
s2('negative_gpu_memory',lambda w:w['arms']['patched']['rec']['after'].update(gpu_used_mib=-1))
def unlisted(w):
 ar=w['arms']['patched']['rec'];p=w['overlay']['overlay_pkg']+'/srt/rust_extensions/unlisted.so'
 q=next(q for q in ar['proof']['processes'] if q['cmdline'].startswith('sglang::scheduler'))
 q['mapped']=sorted(q['mapped']+[p]);ar['proof']['mapped_package_files'].append({'path':p});ar['proof']['mapped_package_files'].sort(key=lambda x:x['path'])
s2('unlisted_so_missing_md5',unlisted)
def mutate_json(p,fn):
 v=json.loads(p.read_text());fn(v);p.write_text(json.dumps(v))
s3('wrong_fetch_group_inventory',post=lambda d:mutate_json(d/'fetch/fetch_state.json',lambda v:next(iter(v['groups'].values())).update(done=0)))
s3('wrong_plan_with_valid_records',lambda w,a,b,k:k.update(b_stage={'items_planned':list(reversed(F.B))}))
s3('copied_item_under_other_tag',lambda w,a,b,k:b.__setitem__(F.B[1],copy.deepcopy(b[F.B[0]])))
s3('duplicate_defect_in_complete_record',lambda w,a,b,k:b[F.B[1]]['defects'].append(copy.deepcopy(b[F.B[1]]['defects'][0])))
s3('witness_and_finite_value',lambda w,a,b,k:b[F.B[1]]['mixed'].update(expert_swap=0.5))
def extra_item(d):
 p=d/'20_part_b/run/items'/f'{F.B[1]}.json';(p.parent/'L999.r0.json').write_bytes(p.read_bytes())
s3('duplicate_across_item_files',post=extra_item)
s2('proof_root_disagrees_with_setup',lambda w:w['arms']['patched']['rec']['proof']['roots'].update(overlay='/another/python/sglang'))
s2('duplicate_pid_in_proof',lambda w:w['arms']['patched']['rec']['proof']['processes'].append(copy.deepcopy(w['arms']['patched']['rec']['proof']['processes'][0])))
def cross_arm(d):
 # Copy JSON evidence between arm files, repairing only the path-specific client output paths to keep the
 # contradiction at the arm/package identities (all individual JSON types remain legal).
 p=d/'02b_tiny';a=json.loads((p/'stock_a/arm.json').read_text());(p/'patched/arm.json').write_text(json.dumps(a))
s2('duplicate_across_arm_files',post=cross_arm)
s3('memory_relational_diagnostic',lambda w,a,b,k:b[F.B[1]].update(memory=dict(max_allocated=900,max_reserved=0,allocated_end=1000)))
s3('build_label_vs_defines',lambda w,a,b,k:b[F.B[1]].update(build='LUT'))
s3('mixed_reported_bound_vs_seal',lambda w,a,b,k:b[F.B[1]]['mixed'].update(bound=100.0))
(ART/'review_attacks.json').write_text(json.dumps(OUT,indent=2)+'\n')
