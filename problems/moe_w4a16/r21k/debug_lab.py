import sys
sys.path.insert(0, 'problems/moe_w4a16')
import harness_local as H

which = sys.argv[1]
m = H.load_module('problems/moe_w4a16/r21k/cand_r21k_zcc_lab.py')
m.ZCL2_SIZES = (16,)
m.ZCL2_SKEW = ()
m.ZCL2_ROUNDS = int(sys.argv[2]) if len(sys.argv) > 2 else 1
m.ZCC_CLS = () if which == 'B' else ((2, 4) if which == 'BOTH' else (int(which[1]),))
weights = H.local_weights()
st = m.prepare({k: v.clone() for k, v in weights.items()})
print('DEBUG LAB DONE', which, flush=True)
