import importlib.util,tempfile,json,shutil
from pathlib import Path
s=importlib.util.spec_from_file_location('r','/home/yannic/Documents/Repos/MuseSparkKernelChallenge/serving/m0_20261104_realprobe/tests/reviewers_regress.py'); r=importlib.util.module_from_spec(s); s.loader.exec_module(r)
def run(name,fn,base='complete',want_nonzero=True):
 d=Path(tempfile.mkdtemp(prefix='rp_review2_mutation_')); (r.fx.complete_tree if base=='complete' else r.fx.clean_tree)(d); fn(d); rc,x=r.fx.summarize(d)
 print(json.dumps(dict(name=name,rc=rc,blockers=x['blockers'],invalid=x['invalid'],incomplete=x['incomplete'],stop=x['stop_tell_t3'])))
 shutil.rmtree(d)
r.run=run; r.part1()
