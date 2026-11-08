"""Remaining final-byte CPU suites after sensitivity.py --full-mutants.

Run with this repo's .venv Python inside one reusable dev-job. No real GPU/provider/network commands.
Reference fixtures operate on synthetic CPU tensors; the shell/operator fixtures substitute private fakes.
"""
import json,os,pathlib,re,shutil,subprocess,sys,tempfile
P=pathlib.Path(__file__).resolve().parents[1];R=P.parents[1]
ART=pathlib.Path(os.environ['DEV_JOB_ARTIFACTS']);OUT=P/'tests/out'
os.environ.update(CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4')
py=[sys.executable,'-B'];runs=[]
def run(label,args,want=0,timeout=900):
    log=ART/(label+'.log')
    with log.open('w') as f:
        p=subprocess.run(args,cwd=R,stdout=f,stderr=subprocess.STDOUT,env=os.environ,timeout=timeout)
    shutil.copy2(log,OUT/log.name)
    txt=log.read_text();match=re.search(r'Ran (\d+) tests?',txt)
    runs.append(dict(label=label,expected_exit=want,actual_exit=p.returncode,
                     unittest_count=int(match[1]) if match else None))
    print(label+': rc '+str(p.returncode)+' (expected '+str(want)+')',flush=True)
    if p.returncode!=want:
        print(txt[-6000:],flush=True)
        raise AssertionError(label)

# Closest fail-first tests use the full pinned reference, independent of the scalar replica.
run('endpoints_v3_before',py+[str(P/'tests/round4_fixtures.py'),'--packet',str(R/'serving/m0e_offline_20261108_v3'),
    'Round4.test_endpoint_reads_tensor'],want=1)
for ver,fam in (('v3','prmt_sc6'),('v2','lut')):
    old=R/('serving/m0e_offline_20261108_'+ver)
    run('full_failure_'+ver+'_before',py+[str(P/'tests/full_failure.py'),'--packet',str(old),
        '--family',fam,'--out',str(OUT/('full_failure_'+ver+'_before.json'))],want=1)
run('subnormal_v3_before',py+[str(P/'tests/coverage_fixture.py'),'--report',str(OUT/'sensitivity_v3_before.json'),
    'Coverage.test_subnormal_bytes_read_with_sensitive_product'],want=1)
for fam in ('lut','prmt_sc6'):
    run('full_failure_'+fam+'_v4_final',py+[str(P/'tests/full_failure.py'),'--packet',str(P),
        '--family',fam,'--out',str(OUT/('full_failure_'+fam+'_v4_final.json'))])

# Read-only source/build-input proof. git archive reads the base; git apply writes only this fresh scratch.
with tempfile.TemporaryDirectory() as td:
    run('make_tree_v4_final',['bash',str(R/'serving/m0e_20261105_v4/tests/make_tree.sh'),td,str(P/'patch.diff')])
    run('device_proof_v4_final',py+['-I',str(R/'serving/m0e_20261105_v4/tests/prove_device_code.py'),
        '--tree',td,'--out',str(OUT/'device_code_proof.json')])

plain=('fixtures','runner_fixtures','idle_fixtures','operator_fixtures','summary_io','deadline_fixtures')
packet=('fix_round','round3_fixtures','transient_results','round4_fixtures')
for name in plain:
    run(name+'_v4_final',py+[str(P/('tests/'+name+'.py'))])
for name in packet:
    run(name+'_v4_final',py+[str(P/('tests/'+name+'.py')),'--packet',str(P)])
run('coverage_v4_final',py+[str(P/'tests/coverage_fixture.py'),'--report',str(OUT/'sensitivity_v4_final.json')])
run('sweep_v4_final',py+[str(P/'tests/sweep.py'),'--packet',str(P),'--out',str(OUT/'sweep_v4_final.json')])
run('ka_index_v4_final',py+[str(P/'tests/ka_index.py'),'--packet',str(P),'--out',str(OUT/'ka_index_v4_final.json')])
idx=json.loads((OUT/'ka_index_v4_final.json').read_text())
assert len(idx)==2 and all(not r['zero_magnitude_tokens'] for r in idx)
run('ka_reference_v4_final',py+[str(P/'tests/ka_reference.py'),'--packet',str(P),'--out',str(OUT/'ka_reference_after.json')])
record=dict(scope='MEASURED CPU only; current suites, expected-failure reproductions explicit',runs=runs,
            unittest_passed=sum(r['unittest_count'] or 0 for r in runs if r['expected_exit']==0),
            expected_failure_runs=sum(r['expected_exit']==1 for r in runs))
(OUT/'suite_counts_v4_final.json').write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps(record,indent=2),flush=True)
