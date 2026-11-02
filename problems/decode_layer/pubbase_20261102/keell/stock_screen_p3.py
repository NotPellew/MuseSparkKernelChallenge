import importlib.util, pathlib, sys, json, os, subprocess
root = pathlib.Path(__file__).resolve().parent
repo = root.parents[3]
spec = importlib.util.spec_from_file_location('preflight', repo/'dev/tools/preflight.py')
pf = importlib.util.module_from_spec(spec); spec.loader.exec_module(pf)
compile_one = pf.compile_one
admissions=[]
def admitted(job):
    avail=int(next(l.split()[1] for l in pathlib.Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable:')))
    utc=subprocess.check_output(['date','-u','+%Y-%m-%d %H:%M:%S UTC'],text=True).strip()
    admissions.append(dict(tag=job['tag'], memavailable_kb=avail, utc=utc))
    (root/'P3_STOCK_ADMISSIONS.json').write_text(json.dumps(admissions,indent=2)+'\n')
    assert os.environ['MAX_JOBS']=='1' and avail >= 10485760, (avail, os.environ.get('MAX_JOBS'))
    return compile_one(job)
pf.compile_one=admitted
sys.exit(pf.main([str(root/'cand_keell_p3.py'),'--base',str(root/'cand_keell_p2.py'),'--jobs','1']))
