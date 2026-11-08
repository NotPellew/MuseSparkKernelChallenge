"""Rule assertions over measured CPU-reference receipts. No expected value comes from the producer/scorer."""
import argparse,json,pathlib,sys,unittest
ap=argparse.ArgumentParser();ap.add_argument('--report',type=pathlib.Path,required=True);a,rest=ap.parse_known_args();sys.argv=[sys.argv[0]]+rest
d=json.loads(a.report.read_text())
class Coverage(unittest.TestCase):
 def test_subnormal_bytes_read_with_sensitive_product(self):
  seen={b for r in d['rows'] if r['family']=='lut' for values in r['subnormal_bytes'].values() for b in values}
  self.assertEqual(seen,set(range(1,8)))
 def test_every_standard_fault_every_token(self):
  required={'y_x2','up_global_col','gate_byte','up_byte','down_byte','gate_fp4','up_fp4','down_fp4','next_expert_scales','layout_next_block','up_sign_flip'}
  self.assertEqual(len(d['rows']),6)
  for r in d['rows']:
   self.assertEqual(set(r['mutant_tokens']),required)
   self.assertTrue(r['replica_equals_pinned']);self.assertEqual(r['zero_tokens'],0)
   self.assertEqual(set(r['pinned_mutant_tokens']),required)
   self.assertTrue(all(r['replica_equals_pinned_mutants'].values()))
   for name in required:self.assertEqual(r['mutant_tokens'][name],r['T']);self.assertEqual(r['pinned_mutant_tokens'][name],r['T'])
 def test_input_and_intermediate_range(self):
  for r in d['rows']:
   self.assertTrue(r['input_exact_bf16']);self.assertTrue(r['finite_fp32_intermediates'])
   self.assertTrue(all(-12<=e<=19 for e in r['input_exponents']))
   self.assertLessEqual(r['input_max'],2**19);self.assertLess(r['input_max'],r['bf16_max'])
   self.assertLess(r['intermediate_max_abs']['square'],2**102)
if __name__=='__main__':unittest.main(verbosity=2)
