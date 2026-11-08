"""Independent rule recomputation. No producer verdict is used. Malformed != negative evidence."""
import argparse, hashlib, json, math
from pathlib import Path
import plan as P
class Missing(ValueError): pass
def num(x, nonnegative=True):
    if type(x) not in (int,float) or not math.isfinite(x) or (nonnegative and x<0): raise Missing('numeric domain')
    return x
def integer(x):
    if type(x) is not int or x<0: raise Missing('integer domain')
    return x
def flag(x):
    if type(x) is not bool: raise Missing('boolean domain')
    return x
def block(d):
    b,e=d['bias'],d['excess']
    if len(b)!=32 or len(e)!=32: raise Missing('block inventory')
    b=[num(x,False) for x in b]; e=[num(x) for x in e]
    return all(abs(x)<0.130 and y<2.70e-3 for x,y in zip(b,e))
def inventory(rows, key, wanted):
    keys=[r[key] for r in rows]
    if len(keys)!=len(wanted) or set(keys)!=set(wanted): raise Missing('exact inventory')
def expected_defines(f):
    base=['-DOKC_NW=16','-DOKC_FAST1=0','-DOKC_EPI4=0','-DOKC_WGS=1']
    extra=(['-DOKC_PRMTSC=1'] if f!='lut' else [])+(['-DOKC_SC6W=1'] if f=='prmt_sc6' else [])
    return [base+extra+['-DOKC_MRND=2','-DOKC_DET=1'],base+extra+['-DOKC_WGSDAI=0','-DOKC_MRND=2','-DOKC_DET=1']]
def library_names(f):
    names=[]
    for d in expected_defines(f):
        tag='_'.join(x.replace('=','').replace('-D','').lower() for x in d+['-DOKC_DQ7=1'])
        if len(tag)>100: tag='h'+hashlib.sha1(tag.encode()).hexdigest()[:16]
        names.append('sgl_msfm_m0d_43628f2d_'+tag+'_sm90a')
    return names
def judge(name,d):
    try:
        ok=[]
        if not isinstance(d,dict): raise Missing('result absent or not object')
        if name in ('widths','handoffs'):
            rows=d['rows']; inventory(rows,'T',P.WIDTHS if name=='widths' else P.HANDOFFS)
            ok.append(num(d['bound'])==2**-4)
            for r in rows:
                t=integer(r['T']); n=integer(r['rows_with_local_route'])
                if n>t: raise Missing('route count exceeds width')
                v=num(r['mixed']); z=integer(r['zero_nonzero']); rej=r['rejected']
                if rej is not None and not isinstance(rej,str): raise Missing('rejection type')
                ok.extend([flag(r['finite']),flag(r['reference_finite']),flag(r['all_empty'])==(n==0),z==0,v<2**-4,rej is None,r['launches']==P.chunks(t),r['libraries']==library_names('prmt_sc6')])
        elif name=='decode-ka':
            rows=d['rows']; keys=[(r['family'],r['T']) for r in rows]
            if len(keys)!=6 or set(keys)!={(f,t) for f in P.FAMILIES for t in (32,64)}: raise Missing('decode inventory')
            for r in rows:
                f=r['family']; ok.extend([flag(r['finite']),flag(r['reference_finite']),integer(r['differing_elements'])==0,integer(r['nonzero_elements'])>0,integer(r['oracle_differing_elements'])==0,
                    r['launches']==P.chunks(r['T']),r['libraries']==library_names(f),r['defines']==expected_defines(f),integer(r['scale_min'])=={'lut':1,'prmt':8,'prmt_sc6':64}[f],integer(r['scale_max'])=={'lut':63,'prmt':63,'prmt_sc6':126}[f]])
        elif name=='global-scale':
            inventory(d['rows'],'item',P.ITEMS)
            for r in d['rows']:
                ok.extend([integer(r['lo'])=={'L1.r0':0,'L59.r2':64}[r['item']],flag(r['finite']),flag(r['reference_finite']),integer(r['differing_elements'])==0,integer(r['distinct_scale_experts'])>0,integer(r['elements'])==32*4096])
        elif name=='mutants':
            clean=d['clean']; ok.extend([flag(clean['finite']),block(clean),num(clean['mixed'])<2**-4])
            cases=d['cases']
            if set(cases)!=set(P.MUTANTS): raise Missing('mutant inventory')
            for n in P.MUTANTS:
                r=cases[n]
                if n.startswith('bank_'):
                    if r['error'] is not None and not isinstance(r['error'],str): raise Missing('inverse error type')
                    ok.append(r['kind']=='inverse' and bool(r['error']))
                elif n in P.MUTANTS[4:]:
                    v=r['mixed']; rej=r['rejected']  # required explicit key, null is not absence
                    if rej is not None and rej not in ('nonfinite output, reference or statistic','exact-zero violation'): raise Missing('unrecognized witness')
                    if v is not None: v=num(v)
                    if v is None and rej is None: raise Missing('missing numeric result and witness')
                    ok.append(r['kind']=='mixed' and (rej is not None or v>=2**-4))
                else: ok.append(r['kind']=='block' and not block(r))
            # The common wrong-column result is observational, never a required caught fault.
            block(d['blind_spot'])
        else: raise Missing('unknown check')
        return 'PASS' if all(ok) else 'FAIL'
    except (KeyError,TypeError,ValueError,OverflowError): return 'INCOMPLETE'
def summarize(out):
    checks={}
    for n in P.CHECKS:
        try:
            d=json.loads((out/(n+'.json')).read_text(),parse_constant=lambda x: (_ for _ in ()).throw(ValueError('nonfinite JSON'))); v=judge(n,d)
        except (OSError,ValueError): d=None; v='INCOMPLETE'
        try: rc=int((out/(n+'.rc')).read_text().strip())
        except (OSError,ValueError): rc=None
        if rc is None or (v=='PASS' and rc!=0): v='INCOMPLETE'
        checks[n]={'verdict':v,'exit_code':rc,'numbers_and_records':d}
    try:
        w=json.loads((out/'warm.json').read_text()); rc=int((out/'warm.rc').read_text())
        expected={(f,tuple(d),name) for f in P.FAMILIES for d,name in zip(expected_defines(f),library_names(f))}
        got=[(r['family'],tuple(r['defines']),r['name']) for r in w['builds']]
        warm='RECORDED' if rc==0 and len(got)==6 and set(got)==expected else 'INCOMPLETE'
    except (OSError,ValueError,TypeError,KeyError): w=None; warm='INCOMPLETE'
    try:
        c=json.loads((out/'cleanup_receipt.json').read_text())
        cleanup='RECORDED' if c['container_absent'] is True and c['scratch_absent'] is True else 'INCOMPLETE'
    except (OSError,ValueError,TypeError,KeyError): c=None; cleanup='INCOMPLETE'
    # Preserve any real FAIL even when another check did not finish.
    vs=[x['verdict'] for x in checks.values()]+[warm,cleanup]
    overall='FAIL' if 'FAIL' in vs else 'INCOMPLETE' if 'INCOMPLETE' in vs else 'PASS'
    return {'scope':'REPORT-ONLY; no serving stage, timing, speed or admission claim','verdict':overall,'checks':checks,'blind_spot_observation':{'verdict':'RECORDED','gate_pass':block(checks['mutants']['numbers_and_records']['blind_spot'])} if checks['mutants']['verdict'] in ('PASS','FAIL') else {'verdict':'INCOMPLETE'},'warm':{'verdict':warm,'record':w},'cleanup':{'verdict':cleanup,'record':c},
      'omitted':{n:'RECORDED: excluded from this preregistered bounded run' for n in ('library-id','guards','soak')}}
def main():
    a=argparse.ArgumentParser(); a.add_argument('out',type=Path); args=a.parse_args()
    d=summarize(args.out); (args.out/'summary.json').write_text(json.dumps(d,indent=2,allow_nan=False)+'\n'); print('M0E_OFFLINE VERDICT '+d['verdict'])
    return {'PASS':0,'FAIL':1,'INCOMPLETE':3}[d['verdict']]
if __name__=='__main__': raise SystemExit(main())
