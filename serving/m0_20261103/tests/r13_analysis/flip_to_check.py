#!/usr/bin/env python3
"""Round 13, CPU only: the corrected flip_to (tests/r12_analysis/chain_amplification.py, Sol R12-S2) on a BF16 tensor,
without importing that script (its module level loads GPU weights): the helper's source is extracted with ast and run on
CPU. Checks: (1) the caller's generator advances (two calls give different patterns); (2) the achieved rel L2 is within
2 % of the target (Sol's counterexample: tensor seed 17, generator seed 1000, target 1.32e-4 gave 6.80e-5 every call);
(3) the realized error is monotone in the inclusion threshold (nested flipped sets).
    .venv/bin/python -I serving/m0_20261103/tests/r13_analysis/flip_to_check.py
"""
import ast
import sys
from pathlib import Path

import torch

SRC = Path(__file__).resolve().parents[1] / "r12_analysis" / "chain_amplification.py"
tree = ast.parse(SRC.read_text())
ns = {"torch": torch, "rel": lambda a, b: float((a.double() - b.double()).norm() / b.double().norm())}
for node in tree.body:
    if isinstance(node, ast.FunctionDef) and node.name in ("flip", "flip_to"):
        exec(compile(ast.Module(body=[node], type_ignores=[]), str(SRC), "exec"), ns)
y = torch.randn((8, 4096), generator=torch.Generator().manual_seed(17)).to(torch.bfloat16)
gen = torch.Generator().manual_seed(1000)
target = 1.32e-4
s0 = gen.get_state().clone()
z1, r1, p1 = ns["flip_to"](y, target, gen)
advanced = not torch.equal(s0, gen.get_state())
z2, r2, p2 = ns["flip_to"](y, target, gen)
different = not torch.equal(z1.view(torch.int16), z2.view(torch.int16))
hit = all(abs(r - target) <= 0.02 * target for r in (r1, r2))
u = torch.rand(y.shape, generator=torch.Generator().manual_seed(3))
step = torch.ones(y.shape, dtype=torch.int16)
errs = [ns["rel"](torch.where(u < p, y.view(torch.int16) + step, y.view(torch.int16)).view(torch.bfloat16), y) for p in (0.001, 0.002, 0.004, 0.008)]
mono = all(a <= b for a, b in zip(errs, errs[1:]))
print(f"generator advanced {advanced}; two calls differ {different}; achieved {r1:.4e} / {r2:.4e} for target {target:.2e} "
      f"(within 2 %: {hit}); nested thresholds monotone {mono} {['%.2e' % e for e in errs]}")
ok = advanced and different and hit and mono
print("FLIP_TO_CHECK", "OK" if ok else "FAIL")
sys.exit(0 if ok else 1)
