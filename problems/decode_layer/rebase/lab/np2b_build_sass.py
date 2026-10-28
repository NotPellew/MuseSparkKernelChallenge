"""Fresh build of one candidate's CUDA extensions (vjeux's + v18's) into its own TORCH_EXTENSIONS_DIR / TRITON_CACHE_DIR
(set by the caller), by loading the module and running its prepare once, with v18 always admitted (lab override of the
deadline). Lab, dev box.
usage: TORCH_EXTENSIONS_DIR=<d>/ext TRITON_CACHE_DIR=<d>/triton python3 .../lab/np2b_build_sass.py <cand.py>"""
import os, sys, time
import torch
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
sys.path.insert(0, os.path.join(REPO, "problems", "decode_layer"))
import local_check as lc  # noqa: E402
import reference  # noqa: E402
m = lc.load_module(sys.argv[1])
m.NP2_V18_S = 1e9
W = reference.generate_weights(reference.WEIGHTS_SEED)
t0 = time.time()
st = m.prepare({k: v.clone() for k, v in W.items()})
torch.cuda.synchronize()
print(f"prepare {time.time() - t0:.1f}s v18 {st.get('v18') is not None} ok {sorted(st.get('v18_ok', ()))}", flush=True)
print("BUILD DONE", os.environ.get("TORCH_EXTENSIONS_DIR"), flush=True)
