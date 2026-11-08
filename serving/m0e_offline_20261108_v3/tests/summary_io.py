"""Real summary CLI on fabricated disk records, including malformed JSON. CPU only."""
import json,pathlib,subprocess,sys,tempfile,unittest
from fixtures import P,records
class SummaryIO(unittest.TestCase):
 def run_case(self,alter):
  with tempfile.TemporaryDirectory() as td:
   out=pathlib.Path(td)
   for n,r in records().items(): (out/(n+'.json')).write_text(json.dumps(r)); (out/(n+'.rc')).write_text('0')
   proof=json.loads((P/'tests/out/device_code_proof.json').read_text())
   warm={'builds':[dict(family=f,defines=b['defines'],name=b['name']) for f,r in proof['builds'].items() for b in r['builds']]}
   (out/'warm.json').write_text(json.dumps(warm)); (out/'warm.rc').write_text('0')
   (out/'cleanup_receipt.json').write_text(json.dumps(dict(container_absent=True,scratch_absent=True)))
   alter(out)
   p=subprocess.run([sys.executable,'-B',str(P/'summary.py'),str(out)],capture_output=True,text=True,timeout=5)
   d=json.loads((out/'summary.json').read_text()); return p.returncode,d
 def test_pass_cli(self):
  rc,d=self.run_case(lambda p:None); self.assertEqual((rc,d['verdict']),(0,'PASS'))
 def test_unparsable_is_incomplete(self):
  rc,d=self.run_case(lambda p:(p/'widths.json').write_text('{bad')); self.assertEqual((rc,d['verdict']),(3,'INCOMPLETE'))
 def test_nan_is_incomplete(self):
  rc,d=self.run_case(lambda p:(p/'widths.json').write_text('{"rows": NaN}')); self.assertEqual((rc,d['verdict']),(3,'INCOMPLETE'))
 def test_missing_warm(self):
  rc,d=self.run_case(lambda p:(p/'warm.json').unlink()); self.assertEqual((rc,d['verdict']),(3,'INCOMPLETE'))
 def test_missing_cleanup(self):
  rc,d=self.run_case(lambda p:(p/'cleanup_receipt.json').unlink()); self.assertEqual((rc,d['verdict']),(3,'INCOMPLETE'))
 def test_missing_exit(self):
  rc,d=self.run_case(lambda p:(p/'widths.rc').unlink()); self.assertEqual((rc,d['verdict']),(3,'INCOMPLETE'))
 def test_fail_retained_beside_missing(self):
  def alter(p):
   r=json.loads((p/'widths.json').read_text()); r['rows'][0]['zero_nonzero']=1; (p/'widths.json').write_text(json.dumps(r)); (p/'global-scale.json').unlink()
  rc,d=self.run_case(alter); self.assertEqual((rc,d['verdict']),(1,'FAIL')); self.assertEqual(d['checks']['global-scale']['verdict'],'INCOMPLETE')
if __name__=='__main__': unittest.main(verbosity=2)
