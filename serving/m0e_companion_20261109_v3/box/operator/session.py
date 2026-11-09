from pathlib import Path
from datetime import datetime, timezone
from decimal import Decimal
import subprocess, json, time, signal, os, fcntl, shutil, sys, re, shlex, hashlib

root=Path('/home/yannic/Documents/Repos/MuseSparkKernelChallenge');os.chdir(root)
ops=Path(__file__).resolve().parent
sys.path.insert(0,str(ops));import stop_plan as SP  # deadlines + bounded stop sequence (tests/test_stop_plan.py)
paths=json.loads((ops/'paths.json').read_text());dest=root/paths['results']
remote=paths['remote'];stamp=ops.name.removeprefix('m0e_ops_')
remoteop=None
fuse='m0e-stop-'+stamp.lower()
ssh=['ssh','-o','BatchMode=yes','-o','ConnectTimeout=8','-o','ServerAliveInterval=5','-o','ServerAliveCountMax=2','okc-h200p']
ssh_e='ssh -o BatchMode=yes -o ConnectTimeout=8 -o ServerAliveInterval=5 -o ServerAliveCountMax=2'
started=False;armed=False;hold=False;start_epoch=None;attempts=0;locks=[];newresult=None;recovery_failed=False;final_verified=False;remote_cleaned=False

def utc():
    subprocess.run(['date','-u'],stdout=(ops/'last_date_utc.txt').open('w'),check=True)
    return datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
def mark(n,s=None): (ops/n).write_text((utc() if s is None else str(s))+'\n')
def event(label,**kw):
    with (ops/'events.jsonl').open('a') as f:f.write(json.dumps({'utc':utc(),'event':label,**kw})+'\n')
# Companion v3 (T3 decision B; Sol's re-check of companion v2, findings 2 and 3): each operator command runs in its own
# transient systemd user scope, one cgroup with an exact unit name (m0e-op-<stamp>-<n>.scope in app.slice) and a hard
# RuntimeMaxSec inside its deadline. Every descendant stays in that cgroup, also an environment-cleared, session-escaped or
# double-forked one. On its deadline, or an interruption: TERM to the scope (systemd), a short grace, then cgroup.kill (the
# kernel ends every member at once; this code signals no PID but its own unreaped child). After a normal exit, whatever is
# left in the scope is killed the same way and logged. Then the cgroup is VERIFIED empty or gone; a populated one at the
# deadline is a survivor finding. SIGINT / SIGTERM are held (signal mask) while a scope is cleaned, and delivered after.
# The scope's RuntimeMaxSec ends it even if this process dies or hangs. A command whose scope was not created never runs.
CG_ROOT=[];UNIT_N=[0]
def cg_root():
    if not CG_ROOT:
        r=subprocess.run(['systemctl','--user','show','--property=ControlGroup','--value'],capture_output=True,text=True,timeout=10)
        if r.returncode or not r.stdout.strip().startswith('/'):raise RuntimeError('USER_MANAGER_CGROUP_UNKNOWN')
        CG_ROOT.append(Path('/sys/fs/cgroup'+r.stdout.strip())/'app.slice')
    return CG_ROOT[0]
def cg_state(cg):
    try:ev=(cg/'cgroup.events').read_text().splitlines()
    except FileNotFoundError:return 'gone'
    return 'populated' if 'populated 1' in ev else 'empty'
def cg_procs(cg):
    try:return [int(x) for x in (cg/'cgroup.procs').read_text().split()]
    except (OSError,ValueError):return []
def end_scope(unit,cg,end,term):
    """TERM to the scope (when `term`), a grace, then cgroup.kill until the cgroup is empty or gone; all by `end`."""
    seen=cg_procs(cg)
    if term and cg_state(cg)=='populated':
        try:subprocess.run(['systemctl','--user','kill','--signal=SIGTERM',unit],capture_output=True,timeout=max(0.1,min(2.0,end-time.monotonic())))
        except subprocess.TimeoutExpired:pass
        g=time.monotonic()+min(1.0,max(0.0,(end-time.monotonic())/3))
        while cg_state(cg)=='populated' and time.monotonic()<g:time.sleep(0.02)
    while cg_state(cg)=='populated':
        try:(cg/'cgroup.kill').write_text('1')
        except OSError:pass
        if time.monotonic()>=end:break
        time.sleep(0.02)
    return seen,cg_state(cg)
def run_scoped(label,args,data,timeout):
    end=time.monotonic()+timeout;UNIT_N[0]+=1;reserve=min(3.0,timeout/4)
    name='m0e-op-%s-%d'%(re.sub('[^a-z0-9]','',stamp.lower()),UNIT_N[0]);unit=name+'.scope'
    try:cg=cg_root()/unit
    except (OSError,subprocess.SubprocessError,RuntimeError) as e:
        event('OPERATOR_COMMAND_NOT_CONTAINED',command=label,error=str(e));return 125,b'',b'\nOPERATOR_COMMAND_NOT_CONTAINED\n'
    argv=['systemd-run','--user','--scope','--collect','--slice=app.slice','--unit='+name,
          '--property=RuntimeMaxSec=%dms'%int(max(0.2,timeout-reserve/2)*1000),'--property=TimeoutStopSec=%dms'%int(max(0.1,reserve/4)*1000),'--']+list(args)
    p=subprocess.Popen(argv,stdin=subprocess.PIPE if data is not None else None,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    rc=None;raised=None;out=err=b''
    try:
        out,err=p.communicate(data,timeout=max(0.01,end-reserve-time.monotonic()));rc=p.returncode
    except BaseException as e:
        raised=e
    old=signal.pthread_sigmask(signal.SIG_BLOCK,{signal.SIGINT,signal.SIGTERM})
    try:
        cut=end if raised is None or isinstance(raised,subprocess.TimeoutExpired) else min(end,time.monotonic()+5)
        seen,st=end_scope(unit,cg,cut,rc is None)
        if rc is None:
            p.kill()   # our own child, not reaped yet: systemd-run before its exec, or the command itself
            try:out,err=p.communicate(timeout=max(0.01,cut-time.monotonic()))
            except subprocess.TimeoutExpired as e:
                out,err=e.stdout or b'',e.stderr or b''
                for f in (p.stdout,p.stderr):
                    if f:f.close()
        out,err=out or b'',err or b''
        head=b'Running as unit: '+unit.encode()+b';'
        contained=err.startswith(head)
        err=err.split(b'\n',1)[1] if contained and b'\n' in err else (b'' if contained else err)
        if not contained:event('OPERATOR_COMMAND_NOT_CONTAINED',command=label,unit=unit,rc=rc)
        if (rc is not None and seen) or st=='populated':
            event('OPERATOR_COMMAND_SURVIVORS',command=label,unit=unit,left_after_exit=seen if rc is not None else [],state_at_end=st)
    finally:
        signal.pthread_sigmask(signal.SIG_SETMASK,old)
    if raised is not None and not isinstance(raised,subprocess.TimeoutExpired):raise raised
    if rc is None:return 124,out,err+b'\nOPERATOR_COMMAND_TIMEOUT\n'
    if not contained:return 125,out,err+b'\nOPERATOR_COMMAND_NOT_CONTAINED\n'
    return rc,out,err
def cmd(label,args,timeout=30,data=None):
    t=time.monotonic()
    try:rc,out,err=run_scoped(label,args,data,timeout)
    except BaseException as e:
        event(label,rc='interrupted',error=type(e).__name__,elapsed_s=round(time.monotonic()-t,3));raise
    (ops/(label+'.stdout')).write_bytes(out);(ops/(label+'.stderr')).write_bytes(err)
    event(label,rc=rc,elapsed_s=round(time.monotonic()-t,3))
    return rc,out,err
def must(label,args,timeout=30,data=None):
    rc,out,err=cmd(label,args,timeout,data)
    if rc:raise RuntimeError(f'{label} rc={rc}; retained stdout/stderr')
    return out
def cloud(label,timeout=30):
    rc,out,_=cmd(label,['bash','h200/vmctl.sh','status'],timeout)
    m=re.search(rb'^state (\S+)',out,re.M)
    return m.group(1).decode() if rc==0 and m else 'UNKNOWN'
def retry(label,args,timeout=30,data=None):
    global attempts,recovery_failed
    # v4 (Sol B4): every series ends SP.RELEASE_TIMEOUT before S+RECOVERY_END, so the idle-flag release fits inside the
    # recovery deadline; none starts when less than 1 s is left (also on a late entry).
    end=SP.retry_end(start_epoch,time.monotonic(),time.time(),label,SP.RELEASE_TIMEOUT);i=0
    if end-time.monotonic()<1:recovery_failed=True;raise RuntimeError('RECOVERY_DEADLINE_PASSED_'+label)
    while True:
        i+=1;attempts+=1
        rc,out,err=cmd(label+f'.attempt{i}',args,min(timeout,max(1,end-time.monotonic())),data)
        # Incremental rsync can observe a disappearing PID file; final fetch verifies an exact inventory.
        if rc==0:return out
        if label=='sync_exact_files' and rc in (23,24):raise RuntimeError(f'{label} nonretryable file/permission error rc={rc}')
        if rc not in (255,124,12,10,30,23,24):raise RuntimeError(f'{label} rc={rc}')
        state=cloud(label+f'.cloud{i}',max(1,min(30,end-time.monotonic())))
        if state=='STOPPED':
            recovery_failed=True;raise RuntimeError('VM_STOPPED_DURING_'+label)
        if start_epoch and time.time()>=start_epoch+SP.RECOVERY_END:
            recovery_failed=True;raise RuntimeError('FUSE_NEAR_DURING_'+label)
        left=end-time.monotonic()
        if left<=0:
            recovery_failed=True;raise RuntimeError('THREE_MINUTE_CONNECTION_RECOVERY_EXHAUSTED_'+label)
        time.sleep(min([5,10,20,30][min(i-1,3)],left))
def idle_check_receipt():
    # v4 (Sol B3): nobody has read the VM's live idle check. Save it in the receipts; go on only if it is one of the two
    # known versions (stop_plan.IDLE_CHECKS), otherwise STOP before the sync and the launch: no guess.
    out=retry('idle_check_script',ssh+['sudo -n cat /usr/local/sbin/okc-idle-check'],20)
    (ops/'vm_idle_check.sh').write_bytes(out);txt=out.decode(errors='replace');v=SP.idle_check_variant(txt)
    (ops/'vm_idle_check.json').write_text(json.dumps({'path':'/usr/local/sbin/okc-idle-check','md5_normalized':SP.idle_check_md5(txt),'variant':v},indent=2)+'\n')
    if v is None:raise RuntimeError('IDLE_CHECK_SCRIPT_IS_NEITHER_KNOWN_VERSION_STOP')
def remote_script(label,name,timeout=30,sudo=False):
    return retry(label,ssh+[('sudo -n ' if sudo else '')+'python3 -'],timeout,(ops/name).read_bytes())
def fetch_result(rel,sub,final=False):
    assert re.fullmatch(r'h200/results/m0e_[0-9TZ]+_[A-Za-z0-9]+',rel)
    target=dest/sub;target.mkdir(exist_ok=True)
    label='fetch_'+sub+('_final' if final else '_'+str(int(time.time())))
    # Read-only remote metadata check before every fetch. Never transfer any weights.
    script="import pathlib,json; p=pathlib.Path("+repr(remote+'/'+rel)+"); rows=[(x.stat().st_size,str(x.relative_to(p))) for x in p.rglob('*') if x.is_file()]; assert p.is_dir(); assert all(n<=200000000 and not f.endswith('.safetensors') for n,f in rows); print(json.dumps({'files':len(rows),'bytes':sum(n for n,f in rows),'largest':sorted(rows,reverse=True)[:10]}))"
    retry(label+'_safety',ssh+['sudo -n python3 -c '+shlex.quote(script)],30)
    retry(label,['rsync','-az','--stats','--max-size=200000000','--exclude=*.safetensors','--rsync-path=sudo -n rsync','-e',ssh_e,'okc-h200p:'+remote+'/'+rel+'/',str(target)+'/'],60)
    if final:
        inv=retry(label+'_sha256',ssh+['cd '+shlex.quote(remote+'/'+rel)+' && sudo -n find . -type f -print0 | sort -z | sudo -n xargs -0 sha256sum'],45)
        (ops/(sub+'_remote_inventory.sha256')).write_bytes(inv)
        expected={}
        for line in inv.decode().splitlines():
            sha,name=line.split('  ',1);expected[name.removeprefix('./')]=sha
        actual={str(p.relative_to(target)):hashlib.sha256(p.read_bytes()).hexdigest() for p in target.rglob('*') if p.is_file()}
        extra=sorted(set(actual)-set(expected))
        missing=sorted(set(expected)-set(actual));changed=sorted(n for n in set(actual)&set(expected) if actual[n]!=expected[n])
        audit={'missing':missing,'changed':changed,'incremental_only':extra,'expected_files':len(expected),'actual_files':len(actual)}
        (ops/'final_fetch_inventory_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
        assert not missing and not changed, 'FINAL_FETCH_INVENTORY_MISMATCH_'+sub
        # A deleted remote file is retained apart from the exact final inventory, never silently discarded.
        for name in extra:
            aside=ops/'incremental_only_files'/sub/name;aside.parent.mkdir(parents=True,exist_ok=True)
            assert not aside.exists();shutil.move(str(target/name),str(aside));actual.pop(name)
        assert actual==expected, 'FINAL_FETCH_INVENTORY_MISMATCH_'+sub
        (ops/(sub+'_fetch_verified.json')).write_text(json.dumps({'verified':True,'files':len(actual),'bytes':sum(p.stat().st_size for p in target.rglob('*') if p.is_file())},indent=2)+'\n')
def pull_operator(label):
    return retry(label,['rsync','-az','--stats','--max-size=200000000','--exclude=*.safetensors','-e',ssh_e,'okc-h200p:'+remoteop+'/',str(ops/'remote_operator')+'/'],45)
def fetch_all(final=True):
    global newresult,final_verified
    if not remoteop:return
    if newresult is None:
        out=retry('discover_results',ssh+['test ! -f '+shlex.quote(remoteop+'/results_path')+' || cat '+shlex.quote(remoteop+'/results_path')],20)
        val=out.decode().strip()
        if val:
            assert val.startswith(remote+'/h200/results/m0e_')
            newresult=val.removeprefix(remote+'/');mark('result_dir.txt',newresult)
    if newresult:
        fetch_result(newresult,'raw_results',final)
        if final:final_verified=True
    pull_operator('pull_operator_'+str(int(time.time())))

def cleanup_remote_operator():
    global remote_cleaned
    if not remoteop:return
    script='''import os,signal,pathlib,json,shutil
p=pathlib.Path(OPDIR)
assert p.parent==pathlib.Path('/home/okc') and p.name.startswith('m0e_ops_')
pidfile=p/'host_memory.pid'
if pidfile.exists():
 pid,st=pidfile.read_text().split()
 try:
  cur=pathlib.Path('/proc')/pid/'stat'
  if cur.read_text().rsplit(') ',1)[1].split()[19]==st:os.kill(int(pid),signal.SIGTERM)
 except (FileNotFoundError,ProcessLookupError):pass
print('HOST_SAMPLER_STOP_REQUESTED')
'''.replace('OPDIR',repr(remoteop))
    retry('stop_host_sampler',ssh+['python3 -c '+shlex.quote(script)],20)
    pull_operator('pull_operator_final')
    if not final_verified and newresult:raise RuntimeError('REFUSE_REMOVE_REMOTE_OP_BEFORE_VERIFIED_FETCH')
    # All operator evidence has been fetched; remove only the newly created operator directory.
    script="import pathlib,shutil,json; p=pathlib.Path("+repr(remoteop)+"); assert p.parent==pathlib.Path('/home/okc') and p.name.startswith('m0e_ops_'); shutil.rmtree(p); print(json.dumps({'operator_dir_removed':not p.exists(),'path':str(p)}))"
    raw=retry('remove_remote_operator',ssh+['python3 -c '+shlex.quote(script)],20)
    (ops/'remote_operator_cleanup.json').write_bytes(raw);remote_cleaned=True

def cleanup_recover():
    global armed
    mark('cleanup.started')
    # Evidence recovery ALWAYS precedes the stop, including exceptional exits. retry() allows up to 3 min.
    if started and remoteop:
        try:
            if not final_verified:fetch_all(True)
            cleanup_remote_operator()
        except BaseException as e:event('EXIT_FETCH_OR_REMOTE_OP_CLEANUP_FAILED',error=str(e))
        # v7 (Yannic 2026-11-08, decision A): delete the box's idle-shutdown flag (box/idle_guard.py; the launcher created it
        # and kept it fresh; its start record in the results dir names the flag's inode): one attempt, ending by
        # S+RECOVERY_END (v4, Sol B4); none at or after it, and none without a known results dir. A flag left on the box is
        # then covered by the stop sequence below, the independent fuse and STOP_NOT_CONFIRMED (PREREG section 1).
        rt=SP.release_timeout(start_epoch,time.time())
        if rt>0 and newresult:cmd('release_idle_flag',ssh+['python3 -I '+shlex.quote(remote+'/serving/m0e_companion_20261109_v3/box/idle_guard.py')+' release '+shlex.quote(remote+'/'+newresult)],rt)
        elif rt>0:event('RELEASE_SKIPPED_NO_RESULTS_DIR')
        else:event('RELEASE_SKIPPED_AT_OR_AFTER_RECOVERY_END')
def cleanup_hold():
    if hold:
        shutil.copy2(ops/'hold_original',root/'h200/HOLD_START')
        assert (ops/'hold_original').read_bytes()==(root/'h200/HOLD_START').read_bytes()
        mark('hold_restored.log','HOLD_START_RESTORED')
def cleanup_stop():
    global armed
    if started:
        # At most two bounded stop attempts (S+RECOVERY_END+1 at the latest, then by S+STOP2_AT), none overlapping the fuse
        # at S+FUSE_AT; status reads until STOPPED or S+CONFIRM_END. stop_plan.py; PREREG_m0e.md section 5.
        mark('stop.requested')
        state,n=SP.stop_sequence(start_epoch,time.time,time.sleep,
            lambda k,t:cmd('stop_attempt'+str(k),['bash','h200/vmctl.sh','stop'],t)[0],
            lambda k,t:cloud('final_state_'+str(k),t),lambda e,**kw:event(e,**kw))
        mark('stop.attempts',n)
    else:state=cloud('final_state_0')
    mark('final_vm_state.log',state)
    if state=='STOPPED' and (root/'h200/HOLD_START').exists():
        mark('stopped.observed');mark('CLEANUP_COMPLETE')
        if armed:cmd('fuse_disarm',['systemctl','--user','stop',fuse+'.timer']);armed=False
    elif started:
        # Contingency: the fuse is left as it is (already fired by now); HOLD_START is restored, so nothing restarts the VM.
        mark('STOP_NOT_CONFIRMED','last state '+state+': stop the VM from the Nebius console now; billing continues until then')
        print('STOP_NOT_CONFIRMED state='+state+': stop the VM from the Nebius console now',flush=True)
    cmd('final_timers',['systemctl','--user','is-active','okc-devbox-keeper.timer','okc-devbox-watchdog.timer','okc-devbox-keeper.service','okc-devbox-watchdog.service'])
    cmd('final_timers_enabled',['systemctl','--user','is-enabled','okc-devbox-keeper.timer','okc-devbox-watchdog.timer'])
    mark('cleanup.finished');print('SESSION_FINISHED state='+state,flush=True)
def deferred(sig,frame):event('INTERRUPT_DEFERRED',signal=sig)
def cleanup():
    # Companion v3 (Sol's re-check of companion v2, finding 3): no interruption cuts the cleanup short. From here on SIGTERM /
    # SIGINT are recorded, not raised (every step below is bounded by its own deadline), and the HOLD restore and the stop
    # sequence run in `finally`, whatever the recovery steps raise. The three parts are v16's cleanup steps, split, unchanged.
    signal.signal(signal.SIGTERM,deferred);signal.signal(signal.SIGINT,deferred)
    try:cleanup_recover()
    except BaseException as e:event('CLEANUP_RECOVERY_FAILED',error=str(e),exception=type(e).__name__)
    finally:
        try:cleanup_hold()
        except BaseException as e:event('HOLD_RESTORE_FAILED',error=str(e),exception=type(e).__name__)
        finally:cleanup_stop()
def interrupt(sig,frame):raise RuntimeError('OPERATOR_SIGNAL_'+str(sig))

try:
    signal.signal(signal.SIGTERM,interrupt);signal.signal(signal.SIGINT,interrupt)
    for p in ['/tmp/okc_devbox_ensure.lock','h200/results/.testfirst_window.lock','h200/results/.h200_exclusive_operations.lock']:
        f=open(p,'a');fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);locks.append(f)
    assert (root/'h200/HOLD_START').is_file()
    shutil.copy2(root/'h200/HOLD_START',ops/'hold_original');hold=True
    mark('session.started')
    must('local_pins',['bash',str(ops/'check_pins.sh')],60)
    must('local_sync_verify',['sha256sum','-c',str(ops/'local_sync_sha256.txt')],60)
    assert cloud('prestart_state')=='STOPPED'
    rc,out,_=cmd('prestart_timers',['systemctl','--user','is-active','okc-devbox-keeper.timer','okc-devbox-watchdog.timer','okc-devbox-keeper.service','okc-devbox-watchdog.service'])
    assert out.decode().splitlines()==['inactive']*4
    rc,out,_=cmd('prestart_timers_enabled',['systemctl','--user','is-enabled','okc-devbox-keeper.timer','okc-devbox-watchdog.timer'])
    assert out.decode().splitlines()==['disabled']*2
    # Set by T3 in paths.json only after Yannic's explicit third-start GO; absent means no start.
    assert re.fullmatch(r'20\d\d-\d\d-\d\dT\d\d:\d\d:\d\dZ',paths.get('earliest_utc','')),'NO_START_WINDOW_SET'
    earliest=datetime.fromisoformat(paths['earliest_utc'].replace('Z','+00:00')).timestamp()
    event('PREPARED_WAITING_FOR_START_WINDOW',earliest_utc=paths['earliest_utc'])
    print('PREPARED; waiting until '+paths['earliest_utc']+'; no VM start yet',flush=True)
    while time.time()<earliest:time.sleep(min(30,earliest-time.time()))
    assert time.time()>=earliest
    assert time.time()-Path('h200/results/.last_start_attempt').stat().st_mtime>=3600
    assert cloud('immediate_prestart_state')=='STOPPED'
    must('immediate_local_pins',['bash',str(ops/'check_pins.sh')],60)
    must('immediate_local_sync_verify',['sha256sum','-c',str(ops/'local_sync_sha256.txt')],60)
    rc,out,_=cmd('immediate_timers',['systemctl','--user','is-active','okc-devbox-keeper.timer','okc-devbox-watchdog.timer','okc-devbox-keeper.service','okc-devbox-watchdog.service'])
    assert out.decode().splitlines()==['inactive']*4
    rc,out,_=cmd('immediate_timers_enabled',['systemctl','--user','is-enabled','okc-devbox-keeper.timer','okc-devbox-watchdog.timer'])
    assert out.decode().splitlines()==['disabled']*2
    mark('price.requested')
    raw=must('spot_price',['/home/yannic/.nebius/bin/nebius','--profile','okc-vm-control','billing','v1alpha1','spot-price','list','--format','json'],60)
    data=json.loads(raw);rows=[r for r in data['items'] if r.get('region')=='eu-north1' and r.get('compute_instance',{}).get('platform')=='gpu-h200-sxm']
    assert len(rows)==1,'AMBIGUOUS_PRICE'
    quote=rows[0];v=Decimal(quote['price']['value'])
    passed=v.is_finite() and Decimal(0)<=v<Decimal(3) and quote['price']['currency'].lower()=='usd' and quote['price']['unit_title']=='GPU hour'
    (ops/'price_gate.json').write_text(json.dumps({'observed_utc':utc(),'quote':quote,'limit':'strictly under 3 USD/GPU hour','pass':bool(passed)},indent=2)+'\n')
    assert passed,'PRICE_GATE_REFUSED_NO_START'
    start_epoch=int(time.time());mark('start_budget_epoch',start_epoch)
    deadline=datetime.fromtimestamp(start_epoch+SP.FUSE_AT,timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')
    mark('fuse.deadline',deadline)
    emergency=ops/'emergency_stop.sh'
    # Companion v3 (T3 decision B; Sol's re-check of companion v2): each fuse call runs in its own transient scope (its own
    # cgroup, exact name m0e-fuse-<stamp>-stop / -status) with RuntimeMaxSec BOUND - 5 s and TimeoutStopSec 2 s, so systemd
    # ends the call and every descendant by BOUND - 3 s; whatever is left after the call returns is killed through the unit
    # and the scope checked, all within BOUND (stop 180 s, status 60 s: the stop plan's allocations). If the user manager does
    # not answer, the call runs directly under timeout(1) instead, still within BOUND. The fuse keeps its own timer unit.
    emergency.write_text('#!/usr/bin/env bash\nset -uo pipefail\ncd '+shlex.quote(str(root))+'\nexec >>'+shlex.quote(str(ops/'emergency_stop.log'))+' 2>&1\ndate -u\ncp -p '+shlex.quote(str(ops/'hold_original'))+' h200/HOLD_START\n'
        'fuse_call() {  # BOUND_S NAME CMD...\n  local bound="$1" unit="m0e-fuse-'+stamp.lower()+'-$2" rc st i; shift 2\n  echo "fuse_call ${unit} bound ${bound}s: $*"\n'
        '  if systemctl --user show --property=Version --value >/dev/null 2>&1; then\n'
        '    systemd-run --user --scope --quiet --collect --slice=app.slice --unit="$unit" --property=RuntimeMaxSec=$((bound - 5)) --property=TimeoutStopSec=2 -- "$@"; rc=$?\n'
        '    systemctl --user kill --signal=SIGKILL "$unit.scope" 2>/dev/null\n'
        '    for i in 1 2 3; do st=$(systemctl --user show --property=ActiveState --value "$unit.scope" 2>/dev/null); [[ "$st" == active || "$st" == deactivating ]] || break; sleep 1; done\n'
        '    echo "fuse_call ${unit} exit ${rc}, scope ${st:-gone}"\n  else\n'
        '    echo "fuse_call ${unit}: the user manager does not answer: run directly under timeout"\n    timeout --kill-after=2 $((bound - 3)) "$@"; rc=$?\n  fi\n  return "$rc"\n}\n'
        'fuse_call '+str(SP.FUSE_STOP_TIMEOUT)+' stop bash h200/vmctl.sh stop\nfuse_call '+str(SP.FUSE_STATUS_TIMEOUT)+' status bash h200/vmctl.sh status\ndate -u\n')
    # This is the unchanged recovery fuse shape, moved to the reviewed 22-minute deadline.
    must('fuse_syntax',['bash','-n',str(emergency)])
    must('fuse_arm',['systemd-run','--user','--unit='+fuse,'--on-calendar='+deadline,'--timer-property=AccuracySec=1s','/usr/bin/bash',str(emergency)],30)
    armed=True
    must('fuse_readback',['systemctl','--user','is-active',fuse+'.timer'])
    must('fuse_deadline_readback',['systemctl','--user','show',fuse+'.timer','-p','NextElapseUSecRealtime'])
    assert time.time()-start_epoch<=20,'STALE_PRICE_GATE'
    (root/'h200/HOLD_START').rename(ops/'HOLD_START.moved')
    mark('start.requested');started=True
    must('start',['bash','h200/vmctl.sh','start'],180)
    retry('ssh_ready',ssh+['true'],20);mark('ssh.ready')
    assert cloud('running_state')=='RUNNING'
    idle_check_receipt()
    if time.time()>=start_epoch+300:raise RuntimeError('FIVE_MINUTE_LAUNCH_CUTOFF')
    retry('sync_exact_files',['rsync','-azR','--stats','--rsync-path=sudo -n rsync','--files-from='+str(ops/'sync_files.txt'),'--exclude=__pycache__/','-e',ssh_e,'./','okc-h200p:'+remote+'/'],80)
    retry('remote_sync_verify',ssh+['cd '+shlex.quote(remote)+' && sha256sum -c -'],60,(ops/'local_sync_sha256.txt').read_bytes())
    retry('remote_pins',ssh+['cd '+shlex.quote(remote)+' && bash -s'],60,(ops/'check_pins.sh').read_bytes())
    retry('remote_preflight',ssh+['bash -s'],75,(ops/'remote_preflight.sh').read_bytes())
    must('local_prerun_pins',['bash',str(ops/'check_pins.sh')],60)
    if time.time()>=start_epoch+295:raise RuntimeError('FIVE_MINUTE_LAUNCH_CUTOFF')
    out=must('create_operator_dir',ssh+['mktemp -d "$HOME/m0e_ops_XXXXXX"'],20)
    remoteop=out.decode().strip();assert re.fullmatch('/home/okc/m0e_ops_[A-Za-z0-9]+',remoteop)
    mark('remote_operator_path',remoteop)
    retry('upload_host_sampler',['rsync','-az','-e',ssh_e,str(ops/'host_memory.sh'),'okc-h200p:'+remoteop+'/'],30)
    # Exactly one launcher request. The remote cutoff check is evaluated at launch; never repeat this command.
    launch='cd '+shlex.quote(remote)+' || exit 90; op='+shlex.quote(remoteop)+'; if [ "$(date -u +%s)" -ge '+str(start_epoch+300)+' ]; then echo 2 > "$op/launcher.exitcode"; echo START_WINDOW_EXPIRED; exit 2; fi; setsid nohup bash "$op/host_memory.sh" '+str(start_epoch+SP.RECOVERY_END)+' >"$op/host_memory.log" 2>&1 </dev/null & hp=$!; st=$(awk \'{print $22}\' /proc/$hp/stat); printf "%s %s\\n" "$hp" "$st" >"$op/host_memory.pid"; setsid nohup flock -n /home/okc/okc_dev/run.lock bash serving/m0e_companion_20261109_v3/box/detached.sh "$op" --fix-perms --hard-end-epoch '+str(start_epoch+SP.BOX_HARD_END)+' >"$op/detached.log" 2>&1 </dev/null &'
    mark('launch.requested')
    rc,_,_=cmd('launch_once',ssh+[launch],20)
    if rc:event('LAUNCH_TRANSPORT_FAILED_NO_REINVOCATION',rc=rc)
    lastpull=0;done=False
    while time.time()<start_epoch+SP.POLL_END:
        out=retry('poll_'+str(int(time.time())),ssh+['op='+shlex.quote(remoteop)+'; if test -f "$op/launcher.exitcode"; then printf "RC "; cat "$op/launcher.exitcode"; fi; if test -f "$op/results_path"; then printf "RESULT "; cat "$op/results_path"; fi; test ! -f "$op/detached.log" || tail -3 "$op/detached.log"'],25)
        txt=out.decode();m=re.search(r'^RESULT '+re.escape(remote)+r'/(h200/results/m0e_[0-9TZ]+_[A-Za-z0-9]+)$',txt,re.M)
        if m:newresult=m.group(1);mark('result_dir.txt',newresult)
        rc_match=re.search(r'^RC (\d+)$',txt,re.M);done=bool(rc_match)
        if time.time()>=start_epoch+300 and not newresult and not done:raise RuntimeError('BATCH_NOT_STARTED_BY_FIVE_MINUTES')
        if done:mark('run.exitcode',rc_match.group(1));mark('run.finished')
        if done or time.time()-lastpull>=60:
            fetch_all(done)
            lastpull=time.time();event('INCREMENTAL_PULL_COMPLETED',final=done,result=newresult)
        if done:break
        time.sleep(10)
    if not done:raise RuntimeError('EIGHTEEN_MINUTE_OPERATOR_LIMIT_FETCH_RESERVE')
    retry('remote_postrun_pins',ssh+['cd '+shlex.quote(remote)+' && bash -s'],60,(ops/'check_pins.sh').read_bytes())
    if newresult:
        # v4 (Sol B5): the launcher's recorded containers: the receipt's (stage 3's, or stage 2b's when stage 3 never ran) and
        # batch_env.txt's stage 2b one, each with the launcher's exact name scheme, each gone now (no wider pattern).
        inspect="import pathlib,json,subprocess,re; d=pathlib.Path("+repr(remote+'/'+newresult)+"); c=json.loads((d/'cleanup_receipt.json').read_text()); e=dict(x.split('=',1) for x in (d/'batch_env.txt').read_text().splitlines() if '=' in x); n2=e['container_2b']; n=c['container']; s=c['scratch']; assert re.fullmatch(r'm0e2b_[0-9]+_[0-9]+',n2) and n in (n2,e.get('container')) and re.fullmatch(r'm0e(2b)?_[0-9]+_[0-9]+',n) and s.startswith('/var/tmp/m0e_weights_'); q={k:not subprocess.run(['docker','ps','-a','-q','--filter','name=^'+k+'$'],capture_output=True,text=True,timeout=10,check=True).stdout.strip() for k in sorted({n,n2})}; print(json.dumps({'receipt':c,'containers_absent_now':q,'container_absent_now':all(q.values()),'scratch_absent_now':not pathlib.Path(s).exists()}))"
        out=retry('batch_cleanup_inspection',ssh+['sudo -n python3 -c '+shlex.quote(inspect)],20)
        (ops/'batch_cleanup_inspection.json').write_bytes(out)
        insp=json.loads(out);assert insp['container_absent_now'] and insp['scratch_absent_now'],'CLEANUP_NOT_VERIFIED'
    mark('session.exitcode',(ops/'run.exitcode').read_text().strip())
except BaseException as e:
    event('SESSION_EXCEPTION',error=str(e),exception=type(e).__name__)
    mark('operator_error.txt',str(e));mark('session.exitcode',90)
    print('OPERATOR_EXCEPTION '+str(e),flush=True)
finally:
    cleanup()
