"""Root VM-HOST operational envelope for a pinned packet, not a kernel/timing validator."""
import time
T0 = time.monotonic()
import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys

CFG = json.loads(Path(sys.argv[1]).read_text())
REPO = Path(CFG['repo']).resolve(strict=True)
RESULT = Path(CFG['host_receipt_dir'])
RESULT.mkdir(parents=True, exist_ok=False)
ENV = {k:v for k,v in os.environ.items() if k not in ('DOCKER_HOST','DOCKER_CONTEXT')}
LIMIT = CFG['limit_s']
assert type(LIMIT) is int and 30 <= LIMIT <= 7200
END = T0 + LIMIT
WORK_END = END - 15
UNIT = 'okc-packet-deadline-' + str(os.getpid())
CID = None
JOB = None
JOBS = Path('/home/okc/okc_dev/jobs')
QUEUE = ['sudo','-n','-u','okc','-H','env','-u','OKC_DEV_STATE','-u','OKC_DEV_NAME',
         'OKC_DEV_LOCAL=1','bash',str(REPO/'h200/remote_dev.sh')]
LOCK = None
R = {'status':'INVALID','started_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
     'budget_s':LIMIT,'config_sha256':hashlib.sha256(Path(sys.argv[1]).read_bytes()).hexdigest()}


def run(argv, check=True, cap=10):
    remaining=END-time.monotonic()
    if remaining<=0:
        raise TimeoutError('whole host invocation budget exhausted')
    p=subprocess.run(argv,env=ENV,capture_output=True,text=True,timeout=min(cap,remaining))
    if check and p.returncode:
        raise RuntimeError(str(argv[:3])+' rc='+str(p.returncode)+' '+p.stderr[-500:])
    return p


def job_dir(qid):
    assert re.fullmatch(r'[0-9]{4}-'+re.escape(CFG['label']),qid) and int(qid[:4])>0,qid
    job=(JOBS/qid).resolve(strict=True)
    assert job.parent==JOBS and job.name==qid,job
    assert list(JOBS.glob(qid+'*'))==[job], 'ambiguous stock job prefix'
    return job


try:
    assert os.geteuid()==0
    assert Path('/proc/1/comm').read_text().strip()=='systemd'
    assert CFG['purpose'] in ('raw-counters','correctness','timing')
    assert isinstance(CFG['argv'],list) and all(type(a) is str for a in CFG['argv']) and CFG['argv']
    assert all(not any(c in a for c in '\n\r\0') for a in CFG['argv'])
    assert re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,23}',CFG['label'])
    assert re.fullmatch(r'h200/results/[A-Za-z0-9_/-]+',CFG['out']) and '..' not in CFG['out'].split('/')
    assert not (REPO/CFG['out']).exists()
    mp=(REPO/CFG['manifest']).resolve(strict=True)
    assert mp.is_relative_to(REPO) and hashlib.md5(mp.read_bytes()).hexdigest()==CFG['manifest_md5']
    canary=Path(CFG['canary_receipt'])
    assert hashlib.sha256(canary.read_bytes()).hexdigest()==CFG['canary_sha256']
    control=json.loads(canary.read_text())
    assert control['status']=='PASS' and control['survivors']==[]
    assert control['exec_client_dead_while_container_children_live'] is True
    assert control['absolute_timer_target_us']==control['absolute_timer_actual_us']
    assert control['unrelated_control_survives'] is True
    states=list(Path('/home/okc/okc_dev/jobs').glob('*/state'))
    assert not [str(p) for p in states if p.read_text().strip() in ('queued','running')]
    LOCK=open('/home/okc/okc_dev/run.lock','a')
    fcntl.flock(LOCK,fcntl.LOCK_EX|fcntl.LOCK_NB)
    ctx=json.loads(run(['docker','context','inspect']).stdout)[0]
    assert ctx['Endpoints']['docker']['Host']=='unix:///var/run/docker.sock'
    info=json.loads(run(['docker','inspect','okc_dev']).stdout)[0]
    candidate_cid=info['Id']
    assert candidate_cid==control['main_container']['id'] and info['Image']==control['main_container']['image']
    assert info['State']['Running'] is True and info['Config']['Cmd']==['sleep','infinity']
    assert info['HostConfig'].get('PidMode','')==''
    pids=run(['docker','top',candidate_cid,'-eo','pid']).stdout.strip().splitlines()[1:]
    assert len(pids)==1,pids
    CID=candidate_cid  # cleanup ownership starts only after every exclusive/quiescent precondition
    R['container_id']=CID
    R['container_image']=info['Image']
    R['canary_sha256']=CFG['canary_sha256']
    # Absolute HOST timer is created BEFORE enqueue/import and is independent of this client.
    expiry_us=int(WORK_END*1000000)
    run(['systemd-run','--unit='+UNIT,'--on-boot='+str(expiry_us)+'us',
         '--timer-property=AccuracySec=1ms','--timer-property=RandomizedDelaySec=0',
         '--property=TimeoutStartSec=8s',shutil.which('docker'),'kill',CID])
    obj=shlex.split(run(['busctl','call','org.freedesktop.systemd1','/org/freedesktop/systemd1',
                        'org.freedesktop.systemd1.Manager','GetUnit','s',UNIT+'.timer']).stdout)[1]
    actual=run(['busctl','get-property','org.freedesktop.systemd1',obj,
                'org.freedesktop.systemd1.Timer','NextElapseUSecMonotonic']).stdout.split()
    assert actual==['t',str(expiry_us)],actual
    service=run(['systemctl','show',UNIT+'.service','-p','ExecStart','-p','TimeoutStartUSec']).stdout
    assert CID in service and 'kill' in service
    R['absolute_workload_end_us']=expiry_us
    R['timer_readback']=actual
    R['kill_service_readback']=service
    outer={'OKC_OUTER_CONTROL_READY':'1','OKC_OUTER_DEADLINE_MONOTONIC':str(expiry_us/1000000)}
    assert all(key not in CFG.get('env',{}) or CFG['env'][key]==value for key,value in outer.items())
    env_args=[]
    for key,value in {**CFG.get('env',{}),**outer}.items():
        assert re.fullmatch('[A-Z_][A-Z0-9_]*',key) and type(value) is str
        assert not any(c in value for c in '\n\r\0')
        env_args.extend(['--env',key+'='+value])
    assert time.monotonic()<WORK_END
    R['queue_submission_uncertain']=True
    LOCK.close();LOCK=None  # stock exclusive worker must be able to take run.lock
    try:
        submitted=run([*QUEUE,'queue','--label',CFG['label'],'--timeout',str(LIMIT),
                       *env_args,'--',*CFG['argv']],check=False,cap=min(30,max(.01,WORK_END-time.monotonic())))
    except subprocess.TimeoutExpired as e:
        output=e.stdout.decode() if isinstance(e.stdout,bytes) else (e.stdout or '')
        try:
            JOB=job_dir(output.removesuffix('\n'))
            R['queue_id']=JOB.name
        except (AssertionError,OSError,UnicodeError):
            pass  # no safely identified job: never infer an ID or resubmit
        raise
    (RESULT/'queue.stdout').write_text(submitted.stdout)
    (RESULT/'queue.stderr').write_text(submitted.stderr)
    JOB=job_dir(submitted.stdout.removesuffix('\n'))
    R['queue_id']=JOB.name
    R['queue_submit_rc']=submitted.returncode
    assert submitted.returncode==0
    R['queue_submission_uncertain']=False
    while True:
        remaining=WORK_END-time.monotonic()
        if remaining<=0:raise TimeoutError('absolute workload cutoff')
        state=(JOB/'state').read_text().strip()
        R['queue_state']=state
        if state not in ('queued','running'):break
        time.sleep(min(.25,remaining))
    assert state in ('done','failed','cancelled'),state
    rc=(JOB/'rc').read_text().strip()
    assert re.fullmatch(r'[0-9]{1,3}',rc) and int(rc)<=255,rc
    R['inner_client_rc']=int(rc)  # actual stock job rc, never the enqueue client's rc
    R['workload_elapsed_s']=time.monotonic()-T0
    assert state=='done' and R['inner_client_rc']==0 and time.monotonic()<WORK_END
    R['candidate_success']=True
except BaseException as e:
    R['error']=type(e).__name__+': '+str(e)
finally:
    # Whole-container teardown also runs after ordinary success. Only this exact full ID is targeted.
    if JOB is not None and not R.get('candidate_success'):
        try:
            assert job_dir(JOB.name)==JOB  # stock cancel also accepts prefixes: recheck uniqueness
            R['queue_cancel_rc']=run([*QUEUE,'cancel',JOB.name,'--force'],check=False,cap=2).returncode
        except BaseException as e:
            R['queue_cancel_error']=type(e).__name__+': '+str(e)
    if CID:
        try:
            run(['docker','kill',CID],check=False,cap=8)
            final=json.loads(run(['docker','inspect',CID],cap=3).stdout)[0]
            R['container_stopped']=final['State']['Running'] is False
        except BaseException as e:
            R['cleanup_error']=type(e).__name__+': '+str(e)
        if R.get('container_stopped'):
            try:
                run(['systemctl','stop',UNIT+'.timer',UNIT+'.service'],check=False,cap=2)
            except BaseException:
                pass
    if JOB is not None:
        try:
            shutil.copyfile(JOB/'log',RESULT/'packet.log')
        except BaseException as e:
            R.pop('candidate_success',None)
            R['log_error']=type(e).__name__+': '+str(e)
    R['elapsed_s']=time.monotonic()-T0
    if R.get('candidate_success') and R.get('container_stopped') and R['elapsed_s']<LIMIT:
        R['status']='COMPLETED_INNER_RC0_CONTAINER_STOPPED'
    R['finished_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat()
    (RESULT/'host_receipt.json').write_text(json.dumps(R,indent=2)+'\n')
    print(json.dumps(R,indent=2),flush=True)
    if LOCK:LOCK.close()
sys.exit(0 if R['status']=='COMPLETED_INNER_RC0_CONTAINER_STOPPED' else 3)
