"""FABRICATED parser/lifecycle controls; no actual disassembler/device action."""
import contextlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import probe as P


def fixture():
    return '\n'.join('Function : _ZN3xp211pair_kernelILi1ELi%dELi%dEEEv\n'
                     ' /*0000*/ MOV R0, 0x%x ; /* 0x1234 */\n'
                     ' /*0010*/ @P0 HMMA.16816.F32 R1, R2, R3, R4 ; /* 0x5678 */'
                     % (g,t,0x110+t if g==1 else 0x120) for g,t in ((1,0),(1,1),(2,0)))


class CPU(unittest.TestCase):
    def test_full_operands_and_stamp(self):
        arms = P.parse(fixture())
        o = P.observations(arms)
        self.assertTrue(o['A_T_single_stamp_xor1'])
        self.assertEqual(o['mechanism_status'],'UNREVIEWED')
        self.assertEqual(arms['A']['instructions'][1], '@P0 HMMA.16816.F32 R1, R2, R3, R4 ;')
        self.assertIn('/* 0x5678 */', '\n'.join(arms['A']['raw']))

    def test_wrong_operand_missing_and_duplicate(self):
        raw = fixture()
        changed = raw.replace('0x111 ;','0x111 ;').replace(
            'Li1EEEv\n /*0000*/ MOV R0, 0x111 ; /* 0x1234 */\n /*0010*/ @P0 HMMA.16816.F32 R1, R2, R3, R4 ;',
            'Li1EEEv\n /*0000*/ MOV R0, 0x111 ; /* 0x1234 */\n /*0010*/ @P0 HMMA.16816.F32 R1, R9, R3, R4 ;')
        self.assertNotEqual(raw, changed)
        self.assertFalse(P.observations(P.parse(changed))['A_T_single_stamp_xor1'])
        with self.assertRaises(ValueError):P.parse(raw.split('Function :')[-1])
        with self.assertRaises(ValueError):P.parse(raw+'\n'+raw)

    def test_actual_binary_identity_and_wrong_file(self):
        # Read/hash only the existing measured object, never load or disassemble it.
        b = P.REPO/'h200/results/testfirst_recovery_20261101T0055Z_jobs/attention-B-numeric-v2_packet/grouping.so'
        self.assertEqual(P.identity(b)['sha256'], P.BINARY_SHA256)
        with self.assertRaises(ValueError):P.identity(P.HERE/'RUN.sh')

    def test_lifecycle_exit_channels_and_freshness(self):
        notes = P.REPO/'dev/research/problem_owners_2026-10-31/attention/b_sass_probe_v1'
        with tempfile.TemporaryDirectory(dir=notes) as tmp:
            base = Path(tmp)/'h200/results'
            base.mkdir(parents=True)
            with patch.object(P,'REPO',Path(tmp)),patch.object(P,'verify'), \
                 patch.object(P,'extract',return_value={'mechanism_status':'UNREVIEWED'}), \
                 patch.dict(os.environ,{'ATTENTION_B_SASS_RELEASE':'test'}), \
                 contextlib.redirect_stdout(io.StringIO()):
                out = base/'ok'
                args=['--seal','test','--binary','/unused','--out',str(out)]
                self.assertEqual(P.main(args),0)
                r=json.loads((out/'outcome.json').read_text())
                self.assertEqual(r['status'],'RAW_SASS_EXTRACTED')
                self.assertFalse(r['gpu_executed'])
                self.assertFalse(r['timing_ready'])
                with self.assertRaises(ValueError):P.main(args)
                with patch.object(P,'extract',side_effect=RuntimeError('failed tool')):
                    out=base/'fail'
                    self.assertEqual(P.main(['--seal','test','--binary','/unused','--out',str(out)]),3)
                    self.assertEqual(json.loads((out/'outcome.json').read_text())['status'],'INVALID')

    def test_seal(self):
        if not (P.HERE/'MANIFEST.json').exists():self.skipTest('preseal')
        import hashlib
        seal=hashlib.md5((P.HERE/'MANIFEST.json').read_bytes()).hexdigest()
        P.verify(seal)
        with self.assertRaises(ValueError):P.verify('0'*32)


if __name__=='__main__':unittest.main()
