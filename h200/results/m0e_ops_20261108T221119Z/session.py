from pathlib import Path
from datetime import datetime, timezone
from decimal import Decimal
import subprocess, json, time, signal, os, fcntl, shutil, sys, re, shlex, hashlib

root=Path('/home/yannic/Documents/Repos/MuseSparkKernelChallenge');os.chdir(root)
ops=Path(__file__).resolve().parent
sys.path.insert(0,str(ops));import bounded;import stop_plan as SP  # deadlines + bounded stop sequence (tests/test_stop_plan.py)
paths=json.loads((ops/'paths.json').read_text());dest=root/paths['results']
remote=paths['remote'];stamp=ops.name.removeprefix('m0e_ops_')
remoteop=None
fuse='m0e-stop-'+stamp.lower()
ssh=['ssh','-o','BatchMode=yes','-o','ConnectTimeout=8','-o','ServerAliveInterval=5','-o','ServerAliveCountMax=2','okc-h200p']
ssh_e='ssh -o BatchMode=yes -o ConnectTimeout=8 -o ServerAliveInterval=5 -o ServerAliveCountMax=2'
started=False;armed=False;hold=False;start_epoch=None;attempts=0;locks=[];newresult=None;recovery_failed=False;final_verified=False;remote_cleaned=False

def budget_end():
    return None if start_epoch is None else start_epoch+SP.CONFIRM_END
def utc():
    rc,out,err=bounded.run(['date','-u'],1,deadline=budget_end())
    if rc: return 'NO_NEW_TIMESTAMP_COMMAND_BUDGET_EXHAUSTED'
    (ops/'last_date_utc.txt').write_bytes(out)
    return datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
def mark(n,s=None): (ops/n).write_text((utc() if s is None else str(s))+'\n')
def event(label,**kw):
    with (ops/'events.jsonl').open('a') as f:f.write(json.dumps({'utc':utc(),'event':label,**kw})+'\n')
def cmd(label,args,timeout=30,data=None):
    t=time.monotonic()
    rc,out,err=bounded.run(args,timeout,data,deadline=budget_end())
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
    script="import pathlib,json; p=pathlib.Path("+repr(remote+'/'+rel)+"); rows=[(x.stat().st_size,str(x.relative_to(p))) for x in p.rglob('*') if x.suffix != '.tmp' and x.is_file()]; assert p.is_dir(); assert all(n<=200000000 and pathlib.Path(f).suffix in {'.json','.jsonl','.txt','.log','.err','.rc','.pid','.exitcode'} for n,f in rows); assert not any(x.is_symlink() for x in p.rglob('*')); print(json.dumps({'files':len(rows),'bytes':sum(n for n,f in rows),'largest':sorted(rows,reverse=True)[:10]}))"
    retry(label+'_safety',ssh+['sudo -n python3 -c '+shlex.quote(script)],30)
    retry(label,['rsync','-az','--stats','--max-size=200000000','--include=*/',*[f'--include=*{s}' for s in ('.json','.jsonl','.txt','.log','.err','.rc','.pid','.exitcode')],'--exclude=*','--rsync-path=sudo -n rsync','-e',ssh_e,'okc-h200p:'+remote+'/'+rel+'/',str(target)+'/'],60)
    if final:
        # xargs -r: an empty durable inventory must stay empty, not hash stdin as a bogus '-' entry.
        inv=retry(label+'_sha256',ssh+['cd '+shlex.quote(remote+'/'+rel)+' && sudo -n find . -type f ! -name '+shlex.quote('*.tmp')+' -print0 | sort -z | sudo -n xargs -r -0 sha256sum'],45)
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

def cleanup():
    global armed
    hold_restored = not hold
    mark('cleanup.started')
    # Evidence recovery ALWAYS precedes the stop, including exceptional exits. retry() allows up to 3 min.
    if started and remoteop:
        try:
            if not final_verified:fetch_all(True)
            cleanup_remote_operator()
        except BaseException as e:event('EXIT_FETCH_OR_REMOTE_OP_CLEANUP_FAILED',error=str(e))
        # Hand the box's idle-shutdown flag back (box/idle_guard.sh; the launcher kept it fresh): one attempt, ending by
        # S+RECOVERY_END (v4, Sol B4); none at or after it: the guard's own expiry releaser on the box hands it back then.
        rt=SP.release_timeout(start_epoch,time.time())
        if rt>0:cmd('release_idle_flag',ssh+['bash '+shlex.quote(remote+'/serving/m0e_offline_20261108_v4/box/idle_guard.sh')+' release'],rt)
        else:event('RELEASE_SKIPPED_AT_OR_AFTER_RECOVERY_END')
    if hold:
        try:
            shutil.copy2(ops/'hold_original',root/'h200/HOLD_START')
            assert (ops/'hold_original').read_bytes()==(root/'h200/HOLD_START').read_bytes()
            hold_restored=True
            mark('hold_restored.log','HOLD_START_RESTORED')
        except Exception as exc:
            # Restoration/receipt failure must never suppress the independent stop sequence.
            try:event('HOLD_START_RESTORE_FAILED',error_type=type(exc).__name__,stop_continues=True)
            except Exception:pass
            try:print('CRITICAL HOLD_START_RESTORE_FAILED: VM STOP CONTINUES',flush=True)
            except Exception:pass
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
    if state=='STOPPED' and hold_restored and (root/'h200/HOLD_START').exists():
        mark('stopped.observed');mark('CLEANUP_COMPLETE')
        if armed:
            cap=SP.command_timeout(start_epoch,time.time(),30)
            if cap:
                rc,_,_=cmd('fuse_disarm',['systemctl','--user','stop',fuse+'.timer'],cap)
                if rc==0: armed=False
            else:event('FUSE_DISARM_SKIPPED_AT_COMMAND_END')
    elif state=='STOPPED':
        try:mark('HOLD_START_RESTORE_FAILED_VM_STOPPED','STOPPED observed; HOLD_START restoration not verified; fuse remains armed')
        except Exception:pass
        try:print('CRITICAL VM STOPPED, HOLD_START RESTORATION NOT VERIFIED; FUSE REMAINS ARMED',flush=True)
        except Exception:pass
    elif started:
        # Contingency: the fuse is left as it is (already fired by now); HOLD_START is restored, so nothing restarts the VM.
        mark('STOP_NOT_CONFIRMED','last state '+state+': stop the VM from the Nebius console now; billing continues until then')
        print('STOP_NOT_CONFIRMED state='+state+': stop the VM from the Nebius console now',flush=True)
    for label,args in (
        ('final_timers',['systemctl','--user','is-active','okc-devbox-keeper.timer','okc-devbox-watchdog.timer','okc-devbox-keeper.service','okc-devbox-watchdog.service']),
        ('final_timers_enabled',['systemctl','--user','is-enabled','okc-devbox-keeper.timer','okc-devbox-watchdog.timer'])):
        cap=SP.command_timeout(start_epoch,time.time(),30)
        if cap:cmd(label,args,cap)
        else:event(label.upper()+'_SKIPPED_AT_COMMAND_END')
    mark('cleanup.finished');print('SESSION_FINISHED state='+state,flush=True)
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
    # Materialized only after the owner confirms this own-start packet and numerics-only basis.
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
    assert paths.get('owner_go') is True and paths.get('numerics_only_confirmed') is True, 'OWNER_GO_AND_NUMERICS_CONFIRMATION_REQUIRED'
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
    # The sealed independent Python fuse replaces fixed shell timeouts (formerly "timeout 15 bash").
    # Its fetch, stop, status and date commands share this session's absolute S+1800 end, including late firing.
    must('fuse_arm',['systemd-run','--user','--unit='+fuse,'--on-calendar='+deadline,'--timer-property=AccuracySec=1s',
         '/usr/bin/python3',str(ops/'emergency_stop.py'),str(root),str(ops),str(start_epoch)],30)
    armed=True
    must('fuse_readback',['systemctl','--user','is-active',fuse+'.timer'])
    must('fuse_deadline_readback',['systemctl','--user','show',fuse+'.timer','-p','NextElapseUSecRealtime'])
    assert time.time()-start_epoch<=20,'STALE_PRICE_GATE'
    (root/'h200/HOLD_START').rename(ops/'HOLD_START.moved')
    mark('start.requested');started=True
    must('start',['bash','h200/vmctl.sh','start'],180)
    retry('ssh_ready',ssh+['true'],20);mark('ssh.ready')
    assert cloud('running_state')=='RUNNING'
    remote_clock=int(retry('remote_clock',ssh+['date -u +%s'],10).decode().strip())
    assert abs(time.time()-remote_clock)<2, 'REMOTE_CLOCK_SKEW'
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
    launch='cd '+shlex.quote(remote)+' || exit 90; op='+shlex.quote(remoteop)+'; if [ "$(date -u +%s)" -ge '+str(start_epoch+300)+' ]; then echo 2 > "$op/launcher.exitcode"; echo START_WINDOW_EXPIRED; exit 2; fi; setsid nohup bash "$op/host_memory.sh" '+str(start_epoch+SP.RECOVERY_END)+' >"$op/host_memory.log" 2>&1 </dev/null & hp=$!; st=$(awk \'{print $22}\' /proc/$hp/stat); printf "%s %s\\n" "$hp" "$st" >"$op/host_memory.pid"; setsid nohup flock -n /home/okc/okc_dev/run.lock bash serving/m0e_offline_20261108_v4/box/detached.sh "$op" --fix-perms --hard-end-epoch '+str(start_epoch+SP.BOX_HARD_END)+' >"$op/detached.log" 2>&1 </dev/null &'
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
    if not done:raise RuntimeError('OFFLINE_WORK_END_FETCH_RESERVE')
    retry('remote_postrun_pins',ssh+['cd '+shlex.quote(remote)+' && bash -s'],60,(ops/'check_pins.sh').read_bytes())
    if newresult:
        # Inspect only this offline packet's recorded container and scratch, independently of the receipt flags.
        inspect="import pathlib,json,subprocess,re; d=pathlib.Path("+repr(remote+'/'+newresult)+"); c=json.loads((d/'cleanup_receipt.json').read_text()); n=c['container']; s=c['scratch']; assert re.fullmatch(r'm0e_offline_[0-9]+_[0-9]+',n) and re.fullmatch(r'/var/tmp/m0e_offline_[A-Za-z0-9_]+',s); q=not subprocess.run(['docker','ps','-a','-q','--filter','name=^'+n+'$'],capture_output=True,text=True,timeout=10,check=True).stdout.strip(); print(json.dumps({'receipt':c,'container_absent_now':q,'scratch_absent_now':not pathlib.Path(s).exists()}))"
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
