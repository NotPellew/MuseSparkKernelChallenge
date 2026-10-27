"""Review-only local check: route table + per-shape output hash + graph-replay timing.

usage: .venv-judge/bin/python /tmp/opencode/cmp_route.py <cand.py> <tag>
Prints one PARSEABLE block per candidate so two runs can be diffed byte for byte
(except the timing column).
"""
import hashlib
import importlib.util
import os
import sys

import torch  # noqa: E402

ROOT = "/home/yannic/Documents/Repos/MuseSparkKernelChallenge"
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "dev", "r5"))
sys.path.insert(0, os.path.join(ROOT, "dev"))

import mock_libs  # noqa: E402

mock_libs.install()

import reference  # noqa: E402
import harness  # noqa: E402

LAYERS = ("qkv_gate", "o", "pooler", "unpooler", "router")
MS = (1, 2, 3, 7, 8, 9, 15, 16, 17, 31, 32, 33, 48, 64, 96, 112, 127, 128, 129, 144, 192, 224, 255, 256, 257)


def main():
    cand, tag = sys.argv[1], sys.argv[2]
    spec = importlib.util.spec_from_file_location("cand_" + tag, cand)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    weights = reference.generate_weights(1234)
    state = mod.prepare({k: v.clone() for k, v in weights.items()})
    print(f"### {tag} cand={cand} md5={hashlib.md5(open(cand,'rb').read()).hexdigest()}")
    print(f"TABLE {sorted((repr(k), repr(v)) for k, v in state['table'].items())}")
    print(f"PRECALT {sorted((repr(k), repr(tuple(sorted(v[0]))), repr(v[1])) for k, v in state['prec_alt'].items())}")
    lt = state.get("lt")
    print(f"LT algos {sorted((repr(k), int(v.numel())) for k, v in (lt['algos'].items() if lt else []))}")
    print(f"LT ws {int(lt['ws'].numel()) if lt else 0} LS tb {int(state['lt_wt'].get('pooler', state.get('zb')).numel()) if state.get('lt_wt') else 0}")
    print(f"LT_FROZEN {sorted((repr(k), repr(v)) for k, v in mod.LT_FROZEN.items())}")
    print(f"LT_WS_BYTES {mod.LT_WS_BYTES} R12_LT {getattr(mod, 'R12_LT', None)} R12_QK {getattr(mod, 'R12_QK', None)} R12_LIB {getattr(mod, 'R12_LIB', None)}")
    bstate = harness.baseline_prepare(weights)
    for layer in LAYERS:
        for m in MS:
            data = reference.generate_input(m, layer, seed=5000 + m)
            n = data["config"]["n"]
            out = mod.kernel_fn(data, state)
            torch_sync = out.detach().cpu().contiguous()
            h = hashlib.blake2b(torch_sync.view(torch.uint8).numpy().tobytes(), digest_size=8).hexdigest()
            r10 = mod._kernel_fn_r10(data, state)
            eq_r10 = bool(out.equal(r10))
            fl = harness.baseline_kernel(data, bstate) if layer != "router" else None
            eq_fl = bool(out.equal(fl)) if fl is not None else "-"
            b = next((bb for bb in mod.M_BUCKETS if m <= bb), mod.M_BUCKETS[-1])
            ch = mod._fmt(state["table"].get((layer, b), ("?",)))
            us = harness.time_graph(mod.kernel_fn, data, state, reps=20)
            print(f"SHAPE {layer:9s} m={m:<4d} ours={mod._r11_ours(layer, m)!s:5s} bucket={b:<3d} "
                  f"entry={ch:24s} eq_r10={eq_r10!s:5s} eq_flinear={eq_fl!s:5s} hash={h} us={us:7.2f}")
    print(f"### {tag} END")


if __name__ == "__main__":
    main()
