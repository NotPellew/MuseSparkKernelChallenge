import os, pathlib, subprocess, time, json, signal, importlib.util, copy
ART=pathlib.Path(os.environ['DEV_JOB_ARTIFACTS'])
ROOT=pathlib.Path(os.environ['DEV_JOB_SCRATCH'])/'repo'
ROWS=[]
def put(p,s):
    p.write_text(s); p.chmod(0o755)
def children(flag):
    out=[]
    for d in pathlib.Path('/proc').iterdir():
        if not d.name.isdigit():continue
        try:
            if f'IDLE_FLAG={flag}'.encode() in (d/'environ').read_bytes().split(b'\0'):
                out.append((int(d.name),(d/'cmdline').read_bytes().replace(b'\0',b' ').decode()))
        except OSError:pass
    return out
def killall(flag):
    for pid,_ in children(flag):
        try:os.kill(pid,9)
        except ProcessLookupError:pass
def waitfor(p):
    end=time.monotonic()+5
    while not p.exists() and time.monotonic()<end:time.sleep(.02)
    assert p.exists(),str(p)
class Case:
    def __init__(self,name,v=6,until=2):
        self.name=name; self.d=ART/'attacks'/name; self.d.mkdir(parents=True)
        self.flag=self.d/'FLAG';self.state=self.d/'FLAG.m0e3';self.owner=self.d/'FLAG.m0e3.guard'
        self.res=self.d/'res';self.res.mkdir(); self.bin=self.d/'bin';self.bin.mkdir()
        self.guard=ROOT/f'serving/m0e_20261105_v{v}/box/idle_guard.sh'
        self.env={**os.environ,'IDLE_FLAG':str(self.flag),'IDLE_GUARD_EVERY':'0.2','IDLE_GUARD_GRACE':'1','IDLE_GUARD_RETRY':'1','CUDA_VISIBLE_DEVICES':''}
        self.until=int(time.time())+until
    def run(self,*args,env=None):return subprocess.run(['bash',str(self.guard),*map(str,args)],env=env or self.env,capture_output=True,text=True,timeout=12)
    def start(self,env=None):return self.run('start',self.res,self.until,env=env)
    def snap(self):return dict(flag=self.flag.exists(),state=self.state.exists(),owner=self.owner.exists(),state_bytes=self.state.read_text() if self.state.is_file() else None,releasers=[pid for pid,cmd in children(self.flag) if ' expire ' in cmd],mtime=self.flag.stat().st_mtime if self.flag.exists() else None)
    def record(self,**kw):
        row={'case':self.name,**kw};ROWS.append(row);print(json.dumps(row),flush=True);killall(self.flag)
    def stubenv(self,**kw):return {**self.env,'PATH':str(self.bin)+':'+os.environ['PATH'],**kw}

# A failed release read is not checked; a single transient EIO is modelled at the shell builtin read.
c=Case('release_read_eio')
r=c.start();c.run('stop',c.res)
put(c.d/'read_fault.sh','read() { if [[ "$(readlink /proc/$BASHPID/fd/0)" == "$IDLE_FLAG.m0e3" ]]; then return 1; fi; builtin read "$@"; }\n')
r2=c.run('release',env={**c.env,'BASH_ENV':str(c.d/'read_fault.sh')})
time.sleep(max(0,c.until+2-time.time()))
c.record(start_rc=r.returncode,release_rc=r2.returncode,release_out=r2.stdout,after_expiry=c.snap())

# The retry loop treats a transient unreadable OWNER as ownership transfer and exits successfully.
c=Case('expiry_owner_read_eio')
put(c.bin/'head','#!/bin/bash\nif [[ -e "$FAULT_ON" ]]; then exit 1; fi\nexec /usr/bin/head "$@"\n')
env=c.stubenv(FAULT_ON=str(c.d/'fault'))
r=c.start(env);c.run('stop',c.res,env=env);(c.d/'fault').touch()
time.sleep(max(0,c.until+2-time.time()));during=c.snap();(c.d/'fault').unlink();time.sleep(1.2)
c.record(start_rc=r.returncode,during_read_fault=during,after_fault_cleared=c.snap())

# Retry does not survive SIGTERM if release fails in the signal handler.
c=Case('term_while_release_fault',until=10)
put(c.bin/'rm','#!/bin/bash\nfor a in "$@"; do [[ "$a" != "$IDLE_FLAG" || ! -e "$FAULT_ON" ]] || exit 1; done\nexec /usr/bin/rm "$@"\n')
env=c.stubenv(FAULT_ON=str(c.d/'fault'));r=c.start(env);c.run('stop',c.res,env=env);(c.d/'fault').touch()
for pid,cmd in children(c.flag):
    if ' expire ' in cmd:os.kill(pid,signal.SIGTERM)
time.sleep(.5);held=c.snap();(c.d/'fault').unlink();time.sleep(1.3)
c.record(start_rc=r.returncode,after_term=held,after_fault_cleared=c.snap())

# Kill just the acquired releaser, rather than the launcher group; the refresher never checks it.
c=Case('kill_releaser_early')
r=c.start()
for pid,cmd in children(c.flag):
    if ' expire ' in cmd:os.kill(pid,signal.SIGKILL)
time.sleep(max(0,c.until+2-time.time()))
c.record(start_rc=r.returncode,after_expiry=c.snap())

# Deterministic two-guard race: A pauses in releaser verification, B succeeds, A's failed abort runs later.
for v in (5,6):
 c=Case(f'abort_race_v{v}',v,until=30)
 put(c.bin/'pgrep','#!/bin/bash\ntouch "$PAUSED"\nwhile [[ ! -e "$CONTINUE" ]]; do /usr/bin/sleep .02; done\nexit 1\n')
 put(c.bin/'sleep','#!/bin/bash\n[[ "$1" != 0.1 ]] || exit 0\nexec /usr/bin/sleep "$@"\n')
 env=c.stubenv(PAUSED=str(c.d/'paused'),CONTINUE=str(c.d/'continue'))
 a=subprocess.Popen(['bash',str(c.guard),'start',str(c.res),str(c.until)],env=env,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
 waitfor(c.d/'paused');resb=c.d/'resb';resb.mkdir();b=c.run('start',resb,c.until)
 before=c.snap();(c.d/'continue').touch();ao,ae=a.communicate(timeout=8);time.sleep(.3)
 c.record(a_rc=a.returncode,b_rc=b.returncode,before_a_abort=before,after_a_abort=c.snap(),a_stderr=ae)

# A FLAG symlink introduced after the one-time type check is followed by touch.
c=Case('flag_symlink_after_plain',until=10)
t=c.d/'target';t.write_text('sentinel');old=int(time.time())-7200;os.utime(t,(old,old))
put(c.bin/'head','#!/bin/bash\nif [[ ! -e "$MARKER" ]]; then /usr/bin/touch "$MARKER"; /usr/bin/ln -s "$TARGET" "$IDLE_FLAG"; fi\nexec /usr/bin/head "$@"\n')
env=c.stubenv(MARKER=str(c.d/'marker'),TARGET=str(t));r=c.start(env);now=t.stat().st_mtime
c.run('stop',c.res,env=env);c.run('release',env=env)
c.record(start_rc=r.returncode,target_original_mtime=old,target_after_start=now,target_after_release=t.stat().st_mtime,target_bytes=t.read_text())

# Partial state on release must not be accepted as a successful hand-back.
c=Case('truncated_state')
r=c.start();c.run('stop',c.res);c.state.write_text('crea');r2=c.run('release');time.sleep(max(0,c.until+2-time.time()))
c.record(start_rc=r.returncode,release_rc=r2.returncode,release_out=r2.stdout,after_expiry=c.snap())

# A transient rm failure is retried on the production default 60-second period without touching the flag.
c=Case('retry_default60',until=1)
put(c.bin/'rm','#!/bin/bash\nfor a in "$@"; do if [[ "$a" == "$IDLE_FLAG" && -e "$FAULT_ON" ]]; then /usr/bin/touch "$ATTEMPTED"; exit 1; fi; done\nexec /usr/bin/rm "$@"\n')
env=c.stubenv(FAULT_ON=str(c.d/'fault'),ATTEMPTED=str(c.d/'attempted'));env.pop('IDLE_GUARD_RETRY')
(c.d/'fault').touch();r=c.start(env);c.run('stop',c.res,env=env);waitfor(c.d/'attempted');held=c.snap();(c.d/'fault').unlink();time.sleep(1.2)
c.record(start_rc=r.returncode,at_failed_release=held,one_second_after_recovery=c.snap())

# Absence/symlink/non-regular refusal matrix: all paths, all special types. No device access needed.
matrix=[]
for field in ('flag','state','owner'):
 for typ in ('symlink','fifo','directory'):
  c=Case('refusal_'+field+'_'+typ);p=getattr(c,field);target=c.d/'target';target.write_text('keep');before=target.stat().st_mtime_ns
  if typ=='symlink':p.symlink_to(target)
  elif typ=='fifo':os.mkfifo(p)
  else:p.mkdir()
  r=c.start();matrix.append(dict(field=field,type=typ,rc=r.returncode,target_same=target.read_text()=='keep' and target.stat().st_mtime_ns==before,processes=children(c.flag)));killall(c.flag)
ROWS.append({'case':'refusal_matrix','rows':matrix});print(json.dumps(ROWS[-1]),flush=True)

def load(name,p):
 s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
f=load('fxs3',ROOT/'serving/m0e_20261105_v6/tests/fixtures_scorer.py')
g=load('fxs2',ROOT/'serving/m0e_20261105_v6/tests/fixtures_stage2b.py')
def s3(name,fn):
 d=ART/'attacks'/name;d.mkdir();w,a,b=f.warm_record(),f.part_a_items(),f.part_b_items();kw={};fn(w,a,b,kw);f.write(d,w,a,b,**kw);rc=f.S.final(d);s=json.loads((d/'summary.json').read_text());ROWS.append(dict(case=name,exit=rc,verdict=s['verdict'],findings=s['findings']));print(json.dumps(ROWS[-1]),flush=True)
def s2(name,fn):
 d0=ART/'attacks'/name;d0.mkdir();d,w=g.build(d0);fn(w);g.write(d,w);rc=g.S.final(d0);s=json.loads((d/'score.json').read_text());ROWS.append(dict(case=name,exit=rc,verdict=s['verdict'],findings=s['findings']));print(json.dumps(ROWS[-1]),flush=True)
s3('hook_T_boolean',lambda w,a,b,kw:b[f.B[0]]['hook']['forwards'][0].update(T=True))
s3('memory_boolean',lambda w,a,b,kw:b[f.B[0]].update(memory=dict(max_allocated=True,max_reserved=True,allocated_end=False)))
s3('items_done_mapping',lambda w,a,b,kw:kw.update(b_stage=dict(verdict='DONE',items_done={t:False for t in b},items_failed=[])))
s3('warm_built_invalid_list',lambda w,a,b,kw:w.update(built=[None,{}]))
s3('phase_times_empty_negative',lambda w,a,b,kw:b[f.B[0]].update(phases=dict(inverse_s=[],reference_s=[-1])))
s2('client_rc_boolean',lambda w:w['arms']['patched']['rec']['clients']['c1'].update(rc=False))
s2('overlay_count_boolean',lambda w:w['overlay'].update(compare_error_count=False))
s2('so_digest_missing',lambda w:(w['overlay']['so_image'].update({next(iter(g.SO)):None}),w['overlay']['so_overlay'].update({next(iter(g.SO)):None}),[x.update(md5=None) for ar in w['arms'].values() for x in ar['rec']['proof']['mapped_package_files']]))
s2('negative_gpu_memory',lambda w:w['arms']['patched']['rec']['after'].update(gpu_used_mib=-1))
(ART/'adversarial.json').write_text(json.dumps(ROWS,indent=2)+'\n')
