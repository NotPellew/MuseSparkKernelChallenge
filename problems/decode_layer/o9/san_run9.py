"""compute-sanitizer driver (o9h): prepare (a9 gates run the routes eagerly), then eager kernel_fn + reference check on
the given shapes. usage: compute-sanitizer --tool X --kernel-name kns=wv9 ... python san_run9.py <cand.py> "<case>;<case>" """
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import local_check as lc  # noqa: E402
import reference  # noqa: E402
mod = lc.load_module(sys.argv[1])
weights = reference.generate_weights(reference.WEIGHTS_SEED)
state = mod.prepare({k: v.clone() for k, v in weights.items()})
for i, text in enumerate(sys.argv[2].split(";")):
    case = lc.parse_case(text, 77 + i)
    ok, msg = lc.check(mod, state, case, weights)
    print("PASS" if ok else "FAIL", text, msg[:120], flush=True)
