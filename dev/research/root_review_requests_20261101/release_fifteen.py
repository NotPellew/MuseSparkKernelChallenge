"""Root-only plan assembly from two fully verified, immutable source inventories."""
import datetime
import hashlib
import json
from pathlib import Path

R=Path(__file__).resolve().parents[3]
D=R/'h200/batches/testfirst_timing_adapter_20261101'
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
review=json.loads((Path(__file__).parent/'review_timing_adapter.json').read_text())
assert review['status']=='FOCUSED_ROOT_CLEAR'
assert sha(D/'ARTIFACTS.sha256')==review['envelope_sha256']
oldpath=R/'h200/batches/testfirst_followup2_20261101.json'
old=json.loads(oldpath.read_text()); timing=json.loads((D/'pending_plan.json').read_text())
assert len(old['jobs'])==13 and sha(oldpath)=='d49075dc787bb8f14f4a6247cb81b3733b472b53cf90dd5b5113e2e3e62073fc'
plan={**old,'status':'FIFTEEN_INDEPENDENTLY_REVIEWED_CONTACT_AND_TIMING_GROUPS_READY','jobs':old['jobs']+timing['jobs']}
plan['sum_hard_caps_s']=sum(j['limit_s'] for j in plan['jobs'])
assert plan['sum_hard_caps_s']==24900
assert len({j['label'] for j in plan['jobs']})==15
assert len({j['out'] for j in plan['jobs']})==15
plan['root_adapter_review']='dev/research/root_review_requests_20261101/review_timing_adapter.json'
plan['guard']='h200/batches/testfirst_timing_adapter_20261101/testfirst_host_queued_timing_v1.py'
plan['guard_md5']='59cd12fcdd471baaa0df4ae087055e21'
plan['sequencer']='h200/batches/testfirst_timing_adapter_20261101/testfirst_window_timing_v1.py'
plan['sequencer_md5']='62b9abd40649634af6deb734a84606b7'
plan['stop_fuse_backstop_s']=36000
plan['timing_interpretation']=timing['interpretation']
plan['I1_B_989TFs']=timing['I1_B_989TFs']
plan['original_thirteen_plan_unchanged']=str(oldpath.relative_to(R))
plan['original_thirteen_priority']='Execute first, no waits for models or timing polish.'
plan['root_release_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat()
planpath=R/'h200/batches/testfirst_followup2_fifteen_20261101.json'
planpath.write_text(json.dumps(plan,indent=2)+'\n')
sources=[R/'h200/results/testfirst_followup2_20261101T0308Z_control/sync_intake.json',D/'sync_intake.json']
files={};checks=[]
for p in sources:
    d=json.loads(p.read_text())
    assert d['status']=='SOURCE_PINS_MATCH' and not d['mismatches_or_missing']
    for row in d['files_sha256']:
        name,seal=row['path'],row['sha256']
        assert sha(R/name)==seal,name
        assert name not in files or files[name]==seal,name
        files[name]=seal
    checks.extend(d['checks'])
for p in [planpath,D/'pending_plan.json',D/'ARTIFACTS.sha256',Path(__file__),Path(__file__).parent/'review_timing_adapter.py',Path(__file__).parent/'review_timing_adapter.json']:
    files[str(p.relative_to(R))]=sha(p)
out=R/'h200/results/testfirst_followup2_fifteen_20261101T0308Z_intake';out.mkdir(exist_ok=True)
listing=out/'sync_files.txt';listing.write_text(''.join(n+'\n' for n in sorted(files)))
report={'schema':2,'generated_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'status':'SOURCE_PINS_MATCH','plan_sha256':sha(planpath),'job_count':15,'labels':[j['label'] for j in plan['jobs']],'sync_file_count':len(files),'sync_list_sha256':sha(listing),'checked_pin_count':len(checks),'mismatches_or_missing':[],'checks':checks,'files_sha256':[{'path':n,'sha256':s} for n,s in sorted(files.items())],'source_inventory_union':[{'path':str(p.relative_to(R)),'sha256':sha(p)} for p in sources],'scope':'Exact verified union of thirteen contact sources and selected I1/I2 timing staging; no directory/cache expansion. Reassert all hashes before sync.'}
(out/'sync_intake.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({k:report[k] for k in ['status','job_count','sync_file_count','checked_pin_count','plan_sha256']}))
