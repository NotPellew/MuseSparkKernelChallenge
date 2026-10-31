"""CPU-only tests for XP1 (no CUDA calls): reference math, analyzer rules on fabricated data, nsys parser, SASS parser."""
import csv
import json
import random
import statistics
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "common"))
import numpy as np  # noqa: E402

import sass_hist  # noqa: E402
import xp1_analyze as an  # noqa: E402
import xp1_ref as ref  # noqa: E402
import xp1_run as run  # noqa: E402


class TestRef(unittest.TestCase):
    def test_numpy_equals_torch(self):
        import torch
        rng = np.random.default_rng(5)
        w = rng.integers(0, 2**32, 4097, dtype=np.uint64).astype(np.uint32)
        t = torch.from_numpy(w.view(np.int32).copy())
        for mix in range(4):
            for n in (0, 1, 4, 9, 28):
                self.assertEqual(ref.np_checksum(mix, n, w), ref.t_checksum(mix, n, t))

    def test_byte_perm_semantics(self):  # CUDA docs: result byte i = byte[(sel>>4i)&7] of {y:x}
        r = ref.np_step(0, 0, np.array([0x03020100], dtype=np.uint32))
        k = ref.kC(0)
        want = 0x00 | (0x02 << 8) | ((k & 0xFF) << 16) | (((k >> 16) & 0xFF) << 24)
        self.assertEqual(int(r[0]), want)

    def test_bf16x2_mul_matches_torch_bf16(self):   # independent: torch CPU bfloat16 multiply (RNE)
        import torch
        rng = np.random.default_rng(9)
        w = ref.np_sanitize(rng.integers(0, 2**32, 20000, dtype=np.uint64).astype(np.uint32))
        for i in range(4):
            got = ref.np_step(3, i, w)
            c = torch.tensor([ref.BF_C[i] & 0xFFFF], dtype=torch.int16).view(torch.bfloat16)
            for half, sh in ((0, 0), (1, 16)):
                h = torch.from_numpy(((w >> sh) & 0xFFFF).astype(np.int32)).to(torch.int16).view(torch.bfloat16)
                want = (h * c).view(torch.int16).numpy().astype(np.uint16)
                self.assertTrue(np.array_equal(((got >> sh) & 0xFFFF).astype(np.uint16), want), (i, half))
        # the chain stays finite/normal/positive (no NaN/Inf/denormal) for all 28 steps on adversarial words
        adv = ref.np_sanitize(np.array([0, 0xFFFFFFFF, 0x80008000, 0x7F807F80, 0x007F007F], dtype=np.uint32))
        y = ref.np_chain(3, 28, adv)
        for sh in (0, 16):
            e = (y >> np.uint32(sh + 7)) & np.uint32(0xFF)
            self.assertTrue(np.all((e > 0) & (e < 255)))

    def test_rot_is_funnelshift(self):
        x = np.array([0x80000001], dtype=np.uint32)
        self.assertEqual(int(ref._np_rot(x, 1)[0]), 0x00000003)


def fab(res: Path, shape="hidden", aa_bad=False, floor_bad=False, p4=True, seed=1):
    rnd = random.Random(seed)
    arms = []
    i = 0
    for u in (2, 4, 8):
        arms.append({"idx": i, "U": u, "N": 0, "MIX": 0, "TAG": 0, "regs": 30, "occ": 4, "name": run.aname(u, 0, 0, 0)}); i += 1
        arms.append({"idx": i, "U": u, "N": 0, "MIX": 0, "TAG": 1, "regs": 30, "occ": 4, "name": run.aname(u, 0, 0, 1)}); i += 1
        for m in (0, 1, 2, 3):
            for n in run.NS:
                arms.append({"idx": i, "U": u, "N": n, "MIX": m, "TAG": 0, "regs": 40, "occ": 3, "name": run.aname(u, n, m, 0)}); i += 1
    for b in (1, 2):
        sizes = {}
        for sname, nb in run.SIZES:
            base = nb / 4.0e12 * 1e6 + 3.0          # a stream at ~4 TB/s plus 3 us ramp
            if floor_bad:
                base = nb / 6e12 * 1e6
            raw = {}
            for a in arms:
                v = []
                for r in range(100):
                    noise = rnd.gauss(0, 0.004)
                    t = base * (1 + noise)
                    if a["TAG"] and aa_bad:
                        t *= 1.04
                    if a["N"] and shape == "exposed" and a["N"] >= 9:
                        t *= 1 + 0.01 * a["N"]
                    v.append(t)
                raw[a["name"]] = v
            sizes[sname] = {"bytes": nb, "raw_net_us": raw}
        (res / f"raw_B{b}.json").write_text(json.dumps({"sizes": sizes, "arms": arms, "so_md5": "abc", "reps": 100, "block": b}))
        if p4:
            (res / f"p4_B{b}.json").write_text(json.dumps({"logs": [{"verdict": "VALID", "reason": "ok"}]}))
    for g in ("sass_gate_warm.json", "sass_gate_measure1.json", "sass_gate_measure2.json"):
        (res / g).write_text(json.dumps({"pass": True}))


class TestAnalyze(unittest.TestCase):
    def run_case(self, **kw):
        with tempfile.TemporaryDirectory() as d:
            res = Path(d)
            fab(res, **kw)
            out, cells = an.analyze(res)
            an.write_outputs(res, out, cells)
            self.assertTrue((res / "xp1_report.md").exists())
            return out

    def test_hidden(self):
        self.assertEqual(self.run_case()["verdict"], "ALU9_HIDDEN")

    def test_exposed(self):
        self.assertEqual(self.run_case(shape="exposed")["verdict"], "ALU9_EXPOSED")

    def test_aa_bad_invalid(self):
        o = self.run_case(aa_bad=True)
        self.assertEqual(o["verdict"], "INVALID")
        self.assertTrue(any("A/A" in x for x in o["invalid"]))

    def test_floor_violation_invalid(self):
        o = self.run_case(floor_bad=True)
        self.assertEqual(o["verdict"], "INVALID")
        self.assertTrue(any("FLOOR" in x for x in o["invalid"]))

    def test_missing_p4_invalid(self):
        self.assertEqual(self.run_case(p4=False)["verdict"], "INVALID")


class TestSass(unittest.TestCase):
    def test_parser_and_gate_reject_folded_ops(self):
        fn = "_ZN3xp110alu_streamILi4ELi9ELi0ELi0EEEvPK4int4xPj"
        ctl = "_ZN3xp110alu_streamILi4ELi0ELi0ELi0EEEvPK4int4xPj"
        txt = (f"Function : {ctl}\n" + "".join(f"        /*{i:04x}*/ LOP3.LUT R0, R1, R2, RZ, 0x3c, !PT ;\n" for i in range(10)) +
               "        /*0100*/ LDG.E.128.CONSTANT R4, desc[UR4][R2.64] ;\n" * 4 +
               f"Function : {fn}\n" + "".join(f"        /*{i:04x}*/ LOP3.LUT R0, R1, R2, RZ, 0x3c, !PT ;\n" for i in range(10)) +
               "        /*0100*/ LDG.E.128.CONSTANT R4, desc[UR4][R2.64] ;\n" * 4)
        h = sass_hist.parse(txt)
        self.assertEqual(h[ctl]["LOP3"], 10)
        arms = [{"U": 4, "N": 0, "MIX": 0, "TAG": 0}, {"U": 4, "N": 9, "MIX": 0, "TAG": 0}]
        g = run.sass_gate(txt, arms)
        self.assertFalse(g["pass"])          # N=9 added no ALU instructions: must be rejected


if __name__ == "__main__":
    unittest.main()
