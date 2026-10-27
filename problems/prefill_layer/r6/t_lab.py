exec(open('/tmp/pf_r6/mock_pre.py').read())
import time
M.LAB = True
M.LAB_BUDGET_S = float(os.environ.get("LABB", "200"))
weights = reference.generate_weights(reference.WEIGHTS_SEED)
t0 = time.time()
state = M.prepare({k: v.clone() for k, v in weights.items()})
print(f"prepare {time.time()-t0:.1f}s", flush=True)
