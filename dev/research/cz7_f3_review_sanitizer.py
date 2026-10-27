import importlib.util
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CANDIDATE = os.path.join(ROOT, "dev/cz7/cand_cz7_f3.py")
sys.path.insert(0, ROOT)
import reference

spec = importlib.util.spec_from_file_location("cand_cz7_f3_sanitizer", CANDIDATE)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
mod._set_smem_caps()
mod.LSK_ONE_PER_SM = mod.WS_ONE_PER_SM
assert mod._lsk_build() is not None, mod._LSK_ERR
weights = reference.generate_weights(reference.WEIGHTS_SEED)
state = {"lc": {}}
for (layer, _), choice in mod.LSKC_TABLE.items():
    if layer not in state["lc"]:
        state[layer] = weights[layer]
        packed, reason = mod._lskc_pack(weights[layer])
        assert packed is not None, (layer, reason)
        state["lc"][layer] = packed

runs = 0
for (layer, bucket), choice in sorted(mod.LSKC_TABLE.items()):
    index = mod.M_BUCKETS.index(bucket)
    low = mod.M_BUCKETS[index - 1] + 1 if index else 1
    for m in sorted({low, bucket}):
        n = reference.out_features(layer, m)
        k = weights[layer].shape[1]
        mod._lskc_exc(state["lc"][layer], mod.LSKC_VARS[choice[1][0]][1] * 16, choice[1][1])
        for probe in (False, True):
            data = reference.generate_input(m, layer, seed=1000 + runs, dist="outliers" if runs % 2 else "normal")
            if probe:
                lc = state["lc"][layer]
                columns = lc["cols"][lc["rows"] < n]
                assert columns.numel()
                data["x"].zero_()
                data["x"][:, columns[0]] = 8.0
            output = mod._run(choice, layer, data["x"], n, state)
            torch.cuda.synchronize()
            ok, message = reference.check_implementation(data, output, weights)
            assert ok, (layer, m, probe, message)
            runs += 1
            print("SAN", layer, m, mod._fmt(choice), "probe" if probe else "random", "OK", flush=True)
print("SANITIZER_DRIVER_OK", runs, flush=True)
