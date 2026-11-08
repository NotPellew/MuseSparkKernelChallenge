"""Independent rule recomputation. No producer verdict is used. Malformed != negative evidence."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import plan as P

KA_MUTANTS=('y_x2','up_global_col','gate_byte','up_byte','down_byte','gate_fp4','up_fp4','down_fp4','next_expert_scales','layout_next_block','up_sign_flip')

class Missing(ValueError):
    pass

def num(x, nonnegative=True):
    if type(x) not in (int, float) or not math.isfinite(x) or (nonnegative and x < 0):
        raise Missing('numeric domain')
    return x

def integer(x, maximum=None):
    if type(x) is not int or x < 0 or (maximum is not None and x > maximum):
        raise Missing('integer domain')
    return x

def flag(x):
    if type(x) is not bool:
        raise Missing('boolean domain')
    return x

def keys(d, required, optional=()):
    if type(d) is not dict or not set(required) <= set(d) or set(d) - set(required) - set(optional):
        raise Missing('record fields')

def block(d):
    b, e = d['bias'], d['excess']
    if type(b) is not list or type(e) is not list or len(b) != 32 or len(e) != 32:
        raise Missing('block inventory')
    b = [num(x, False) for x in b]
    e = [num(x) for x in e]
    return all(abs(x) < 0.130 and y < 2.70e-3 for x, y in zip(b, e))

def inventory(rows, key, wanted):
    if type(rows) is not list:
        raise Missing('inventory type')
    found = [r[key] for r in rows]
    if len(found) != len(wanted) or set(found) != set(wanted):
        raise Missing('exact inventory')

def expected_defines(f):
    base = ['-DOKC_NW=16', '-DOKC_FAST1=0', '-DOKC_EPI4=0', '-DOKC_WGS=1']
    extra = (['-DOKC_PRMTSC=1'] if f != 'lut' else []) + (['-DOKC_SC6W=1'] if f == 'prmt_sc6' else [])
    return [base + extra + ['-DOKC_MRND=2', '-DOKC_DET=1'], base + extra + ['-DOKC_WGSDAI=0', '-DOKC_MRND=2', '-DOKC_DET=1']]

def library_names(f):
    names = []
    for d in expected_defines(f):
        tag = '_'.join(x.replace('=', '').replace('-D', '').lower() for x in d + ['-DOKC_DQ7=1'])
        if len(tag) > 100:
            tag = 'h' + hashlib.sha1(tag.encode()).hexdigest()[:16]
        names.append('sgl_msfm_m0d_43628f2d_' + tag + '_sm90a')
    return names

def launch_path(r, t):
    launches = r['launches']
    if type(launches) is not list:
        raise Missing('launch list')
    for row in launches:
        if type(row) is not list or len(row) != 2 or integer(row[0], 384) == 0 or row[1] not in ('main', 'small'):
            raise Missing('launch domain')
    return launches == P.chunks(t)

def judge(name, d):
    try:
        ok = []
        if name in ('widths', 'handoffs'):
            keys(d, ('rows', 'bound'), ('verdict',))
            rows = d['rows']
            inventory(rows, 'T', P.WIDTHS if name == 'widths' else P.HANDOFFS)
            ok.append(num(d['bound']) == 2**-4)
            for r in rows:
                keys(r, ('T','finite','reference_finite','rows_with_local_route','all_empty','zero_nonzero','mixed','rejected','launches','libraries'))
                t = integer(r['T'])
                n = integer(r['rows_with_local_route'], t)
                # Token i has i%4 local routes, independently of the random inputs/seed.
                if n != t - ((t + 3) // 4) or flag(r['all_empty']) != (t == 1):
                    raise Missing('missing or contradictory mixed arithmetic coverage')
                v = num(r['mixed'])
                z = integer(r['zero_nonzero'], ((t + 3) // 4) * 4096)
                rej = r['rejected']
                if rej is not None and (type(rej) is not str or not rej.strip()):
                    raise Missing('rejection type')
                if n == 0 and v != 0:
                    raise Missing('all-empty statistic must be zero')
                ok.extend([flag(r['finite']), flag(r['reference_finite']), z == 0, v < 2**-4, rej is None,
                           launch_path(r,t), r['libraries'] == library_names('prmt_sc6')])
        elif name == 'decode-ka':
            keys(d, ('rows',), ('verdict',))
            rows = d['rows']
            found = [(r['family'], r['T']) for r in rows]
            if len(found) != 6 or set(found) != {(f,t) for f in P.FAMILIES for t in (32,64)}:
                raise Missing('decode inventory')
            for r in rows:
                keys(r, ('family','T','finite','reference_finite','differing_elements','oracle_differing_elements','nonzero_elements','launches','libraries','defines','sc6','scale_min','scale_max','mutant_tokens','replica_differing_elements','input_exponents','subnormal_bytes'))
                f = r['family']; t = integer(r['T']); size = t * 4096
                diff = integer(r['differing_elements'], size)
                oracle_diff = integer(r['oracle_differing_elements'], size)
                nz = integer(r['nonzero_elements'], size)
                keys(r['mutant_tokens'], KA_MUTANTS)
                keys(r['subnormal_bytes'], ('gate','up','down'))
                for values in r['subnormal_bytes'].values():
                    if type(values) is not list or any(type(v) is not int or not 1<=v<=7 for v in values) or values!=sorted(set(values)):
                        raise Missing('subnormal byte inventory')
                if f!='lut' and any(r['subnormal_bytes'].values()):
                    raise Missing('non-LUT subnormal claim contradicts scale family')
                counts=[integer(r['mutant_tokens'][name],t) for name in KA_MUTANTS]
                exponents=r['input_exponents']
                if type(exponents) is not list or len(exponents)!=t or any(type(e) is not int or not -12<=e<=19 for e in exponents):
                    raise Missing('known-answer input domain')
                ok.extend([all(n==t for n in counts),integer(r['replica_differing_elements'],size)==0])
                ok.extend([flag(r['finite']), flag(r['reference_finite']), diff == 0, oracle_diff == 0, nz == t,
                           launch_path(r,t), r['libraries'] == library_names(f), r['defines'] == expected_defines(f),
                           flag(r['sc6']) == (f == 'prmt_sc6'),
                           integer(r['scale_min'],255) == {'lut':1,'prmt':8,'prmt_sc6':64}[f],
                           integer(r['scale_max'],255) == {'lut':63,'prmt':63,'prmt_sc6':126}[f]])
            covered={v for r in rows if r['family']=='lut' for values in r['subnormal_bytes'].values() for v in values}
            ok.append(covered==set(range(1,8)))
        elif name == 'global-scale':
            keys(d, ('rows',), ('verdict',))
            inventory(d['rows'], 'item', P.ITEMS)
            for r in d['rows']:
                keys(r, ('item','lo','finite','reference_finite','differing_elements','distinct_scale_experts','elements'))
                if integer(r['elements'],32*4096) != 32*4096:
                    raise Missing('real reference output inventory')
                lo = integer(r['lo'],224)
                if lo % 32:
                    raise Missing('expert offset domain')
                ok.extend([lo == {'L1.r0':0,'L59.r2':64}[r['item']], flag(r['finite']), flag(r['reference_finite']),
                           integer(r['differing_elements'],32*4096) == 0, integer(r['distinct_scale_experts'],32) > 0])
        elif name == 'mutants':
            keys(d, ('clean','cases','blind_spot'), ('verdict',))
            clean = d['clean']; keys(clean, ('finite','bias','excess','mixed'))
            ok.extend([flag(clean['finite']), block(clean), num(clean['mixed']) < 2**-4])
            cases = d['cases']; keys(cases, P.MUTANTS)
            for n in P.MUTANTS:
                r = cases[n]
                if n.startswith('bank_'):
                    keys(r, ('kind','error'))
                    if r['kind'] != 'inverse' or (r['error'] is not None and type(r['error']) is not str):
                        raise Missing('inverse evidence domain')
                    ok.append(r['error'] is not None and bool(r['error'].strip()))
                elif n in P.MUTANTS[4:]:
                    keys(r, ('kind','mixed','rejected'))
                    v = r['mixed']; rej = r['rejected']
                    if r['kind'] != 'mixed' or (rej is not None and rej not in ('nonfinite output, reference or statistic','exact-zero violation')):
                        raise Missing('mixed witness domain')
                    if v is not None:
                        v = num(v)
                    if (v is None) == (rej is None):
                        raise Missing('numeric and witness must be exclusive and complete')
                    ok.append(rej is not None or v >= 2**-4)
                else:
                    keys(r, ('kind','bias','excess'))
                    if r['kind'] != 'block':
                        raise Missing('block evidence kind')
                    ok.append(not block(r))
            keys(d['blind_spot'], ('bias','excess'))
            block(d['blind_spot'])
        else:
            raise Missing('unknown check')
        return 'PASS' if all(ok) else 'FAIL'
    except (KeyError,TypeError,ValueError,OverflowError):
        return 'INCOMPLETE'

def unique_object(pairs):
    d = {}
    for k,v in pairs:
        if k in d:
            raise Missing('duplicate JSON field')
        d[k] = v
    return d

def read_json(path):
    return json.loads(path.read_text(), object_pairs_hook=unique_object,
                      parse_constant=lambda x: (_ for _ in ()).throw(Missing('nonfinite JSON')))

def exit_code(path):
    try:
        return integer(int(path.read_text().strip()),255)
    except (OSError,ValueError):
        return None

def summarize(out):
    checks = {}
    for n in P.CHECKS:
        try:
            d = read_json(out / (n+'.json')); v = judge(n,d)
        except (OSError,ValueError):
            d = None; v = 'INCOMPLETE'
        rc = exit_code(out/(n+'.rc'))
        exit_evidence = 'RECORDED' if rc is not None else 'INCOMPLETE'
        # Missing process evidence cannot erase a valid numerical FAIL.
        if v == 'PASS' and rc != 0:
            v = 'INCOMPLETE'
        checks[n] = {'verdict':v,'exit_code':rc,'exit_evidence':exit_evidence,'numbers_and_records':d}
    try:
        w = read_json(out/'warm.json'); rc = exit_code(out/'warm.rc')
        keys(w, ('builds',), ('verdict',))
        for r in w['builds']: keys(r, ('family','defines','name'))
        expected = {(f,tuple(d),name) for f in P.FAMILIES for d,name in zip(expected_defines(f),library_names(f))}
        got = [(r['family'],tuple(r['defines']),r['name']) for r in w['builds']]
        warm = 'RECORDED' if rc == 0 and len(got) == 6 and set(got) == expected else 'INCOMPLETE'
    except (OSError,ValueError,TypeError,KeyError):
        w = None; warm = 'INCOMPLETE'
    try:
        c = read_json(out/'cleanup_receipt.json')
        keys(c, ('container_absent','scratch_absent'), ('container','scratch','runner_exit'))
        if 'runner_exit' in c: integer(c['runner_exit'],255)
        cleanup = 'RECORDED' if c['container_absent'] is True and c['scratch_absent'] is True else 'INCOMPLETE'
    except (OSError,ValueError,TypeError,KeyError):
        c = None; cleanup = 'INCOMPLETE'
    vs = [x['verdict'] for x in checks.values()] + [warm,cleanup]
    overall = 'FAIL' if 'FAIL' in vs else 'INCOMPLETE' if 'INCOMPLETE' in vs else 'PASS'
    observation = {'verdict':'RECORDED','gate_pass':block(checks['mutants']['numbers_and_records']['blind_spot'])} if checks['mutants']['verdict'] in ('PASS','FAIL') else {'verdict':'INCOMPLETE'}
    return {'scope':'REPORT-ONLY; no serving stage, timing, speed or admission claim','verdict':overall,'checks':checks,
            'blind_spot_observation':observation,'warm':{'verdict':warm,'record':w},'cleanup':{'verdict':cleanup,'record':c},
            'omitted':{n:'RECORDED: excluded from this preregistered bounded run' for n in ('library-id','guards','soak')}}

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('out',type=Path); args = ap.parse_args()
    d = summarize(args.out)
    (args.out/'summary.json').write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
    print('M0E_OFFLINE VERDICT '+d['verdict'])
    return {'PASS':0,'FAIL':1,'INCOMPLETE':3}[d['verdict']]
if __name__ == '__main__':
    raise SystemExit(main())
