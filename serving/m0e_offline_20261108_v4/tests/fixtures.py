"""Rule-derived fixtures. No torch, CUDA, cloud, Docker or network. Synthetic records are not GPU coverage."""
import copy, importlib.util, json, math, os, pathlib, sys, unittest
P=pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0,str(P)); import summary as S, plan as R
PROOF=json.loads((P/'tests/out/device_code_proof.json').read_text())
def names(f): return [b['name'] for b in PROOF['builds'][f]['builds']]
if os.environ.get('M0E_FIXTURE_BASELINE')=='1':
    spec0=importlib.util.spec_from_file_location('baseline',P/'tests/out/baseline_summary.py'); S=importlib.util.module_from_spec(spec0); spec0.loader.exec_module(S)
sp_path=P.parents[0]/'m0e_20261105_v4/box/operator/stop_plan.py' if os.environ.get('M0E_FIXTURE_BASELINE')=='1' else P/'box/operator/stop_plan.py'
spec=importlib.util.spec_from_file_location('stop_plan', sp_path); SP=importlib.util.module_from_spec(spec); spec.loader.exec_module(SP)
def row(t):
    return dict(T=t, finite=True, reference_finite=True, rows_with_local_route=t-((t+3)//4), all_empty=t==1,
                zero_nonzero=0, mixed=0.0, rejected=None, launches=R.chunks(t),libraries=names('prmt_sc6'))
def records():
    return {'widths':dict(rows=[row(t) for t in R.WIDTHS],bound=2**-4,verdict='PASS'),
      'handoffs':dict(rows=[row(t) for t in R.HANDOFFS],bound=2**-4,verdict='PASS'),
      'decode-ka':dict(rows=[dict(family=f,T=t,finite=True,reference_finite=True,differing_elements=0,oracle_differing_elements=0,nonzero_elements=t,launches=R.chunks(t),
          defines=defines(f),sc6=f=='prmt_sc6',mutant_tokens={n:t for n in ('y_x2','up_global_col','gate_byte','up_byte','down_byte','gate_fp4','up_fp4','down_fp4','next_expert_scales','layout_next_block','up_sign_flip')},replica_differing_elements=0,input_exponents=[8]*t,subnormal_bytes={'gate':list(range(1,8)) if f=='lut' else [],'up':[],'down':[]},libraries=names(f),scale_min={'lut':1,'prmt':8,'prmt_sc6':64}[f],scale_max={'lut':63,'prmt':63,'prmt_sc6':126}[f]) for f in R.FAMILIES for t in (32,64)],verdict='PASS'),
      'global-scale':dict(rows=[dict(item=i,lo=0 if i=='L1.r0' else 64,finite=True,reference_finite=True,differing_elements=0,distinct_scale_experts=32,elements=32*4096) for i in R.ITEMS],verdict='PASS'),
      'mutants':dict(clean=dict(finite=True,bias=[0.0]*32,excess=[0.0]*32,mixed=0.0),cases={n:dict(kind='inverse',error='inverse mismatch') if n.startswith('bank_') else dict(kind='mixed',mixed=0.25,rejected=None) if n in R.MUTANTS[4:] else dict(kind='block',bias=[0.2]*32,excess=[0.0]*32) for n in R.MUTANTS},blind_spot=dict(bias=[0.0]*32,excess=[0.0]*32),verdict='PASS')}
def defines(f):
    base=['-DOKC_NW=16','-DOKC_FAST1=0','-DOKC_EPI4=0','-DOKC_WGS=1']
    extra=(['-DOKC_PRMTSC=1'] if f!='lut' else [])+(['-DOKC_SC6W=1'] if f=='prmt_sc6' else [])
    return [base+extra+['-DOKC_MRND=2','-DOKC_DET=1'],base+extra+['-DOKC_WGSDAI=0','-DOKC_MRND=2','-DOKC_DET=1']]
class Rules(unittest.TestCase):
    def test_good(self):
        for n,d in records().items(): self.assertEqual(S.judge(n,d),'PASS',n)
    def test_missing_result(self):
        for n in R.CHECKS: self.assertEqual(S.judge(n,None),'INCOMPLETE')
    def test_empty_is_incomplete(self):
        for n in R.CHECKS: self.assertEqual(S.judge(n,{'verdict':'PASS'}),'INCOMPLETE')
    def test_inventory(self):
        for n in R.CHECKS[:4]:
            d=records()[n]; d['rows'].pop(); self.assertEqual(S.judge(n,d),'INCOMPLETE')
    def test_duplicate(self):
        d=records()['widths']; d['rows'].append(d['rows'][0]); self.assertEqual(S.judge('widths',d),'INCOMPLETE')
    def test_missing_not_null(self):
        d=records()['widths']; del d['rows'][0]['rejected']; self.assertEqual(S.judge('widths',d),'INCOMPLETE')
    def test_zero_rule(self):
        d=records()['widths']; d['rows'][0]['zero_nonzero']=1; self.assertEqual(S.judge('widths',d),'FAIL')
    def test_strict_bound(self):
        d=records()['handoffs']; d['rows'][0]['mixed']=2**-4; self.assertEqual(S.judge('handoffs',d),'FAIL')
    def test_bad_statistics(self):
        for x in (True,-0.01,math.nan,math.inf,'0'):
            d=records()['widths']; d['rows'][2]['mixed']=x; self.assertEqual(S.judge('widths',d),'INCOMPLETE')
    def test_wrong_path(self):
        d=records()['handoffs']; d['rows'][2]['launches']=[[384,'main'],[1,'small']]; self.assertEqual(S.judge('handoffs',d),'FAIL')
    def test_finite(self):
        d=records()['widths']; d['rows'][0]['reference_finite']=False; self.assertEqual(S.judge('widths',d),'FAIL')
    def test_decode_wrong(self):
        d=records()['decode-ka']; d['rows'][0]['differing_elements']=1; self.assertEqual(S.judge('decode-ka',d),'FAIL')
    def test_decode_zero(self):
        d=records()['decode-ka']; d['rows'][0]['nonzero_elements']=0; self.assertEqual(S.judge('decode-ka',d),'FAIL')
    def test_family_path(self):
        d=records()['decode-ka']; d['rows'][0]['defines']=defines('prmt'); self.assertEqual(S.judge('decode-ka',d),'FAIL')
    def test_global_offset(self):
        d=records()['global-scale']; d['rows'][0]['lo']=64; self.assertEqual(S.judge('global-scale',d),'FAIL')
    def test_global_distinct(self):
        d=records()['global-scale']; d['rows'][0]['distinct_scale_experts']=0; self.assertEqual(S.judge('global-scale',d),'FAIL')
    def test_missing_mutant(self):
        d=records()['mutants']; del d['cases']['norm_channel']; self.assertEqual(S.judge('mutants',d),'INCOMPLETE')
    def test_uncaught(self):
        d=records()['mutants']; d['cases']['norm_channel']['bias']=[0.0]*32; self.assertEqual(S.judge('mutants',d),'FAIL')
    def test_clean_failure(self):
        d=records()['mutants']; d['clean']['mixed']=2**-4; self.assertEqual(S.judge('mutants',d),'FAIL')
    def test_missing_inverse_error(self):
        d=records()['mutants']; del d['cases']['bank_byte']['error']; self.assertEqual(S.judge('mutants',d),'INCOMPLETE')
    def test_explicit_no_inverse_error(self):
        d=records()['mutants']; d['cases']['bank_byte']['error']=None; self.assertEqual(S.judge('mutants',d),'FAIL')
    def test_one_sided_excess(self):
        d=records()['mutants']; d['cases']['norm_channel']['bias']=[0.0]*32; d['cases']['norm_channel']['excess']=[-1.0]*32; self.assertEqual(S.judge('mutants',d),'INCOMPLETE')
    def test_stop_envelope(self): self.assertEqual(SP.CONFIRM_END,1800); self.assertEqual(SP.FUSE_AT+15+SP.FUSE_STOP_TIMEOUT+SP.FUSE_STATUS_TIMEOUT,1800)
    def test_stop_never_after_cutoff(self):
        calls=[]; clock=[SP.STOP_SESSION_END]
        state,_=SP.stop_sequence(0,lambda:clock[0],lambda s:clock.__setitem__(0,clock[0]+s),lambda k,t:calls.append((k,t)),lambda k,t:'STOPPED',lambda *a,**k:None)
        self.assertEqual(calls,[]); self.assertEqual(state,'STOPPED')
    def test_budget_clip(self):
        self.assertEqual(R.allowance('widths',100,105),5); self.assertEqual(R.allowance('widths',106,105),0)
if __name__=='__main__': unittest.main(verbosity=2)
