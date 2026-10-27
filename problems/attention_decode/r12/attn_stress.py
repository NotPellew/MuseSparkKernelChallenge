"""attention judge-like stress: kernel_fn captured ONCE per shape, then per replay a fresh input copied in, a 256 MB L2
flush, replay, reference check. usage: python attn_stress.py <cand.py> <reps> "<shape>;<shape>;..." """
import sys
import torch
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
import harness_ad as H  # noqa: E402
import reference as R  # noqa: E402
mod = H.load_module(sys.argv[1])
reps = int(sys.argv[2])
flush = torch.empty(256 * 2**20 // 4, device="cuda")
ok_all = True
for si, shape in enumerate([c for c in sys.argv[3].split(";") if c.strip()]):
    kw = H.parse(shape)
    data = R.generate_input(seed=61000 + 1000 * si, **kw)
    route = mod._choice(data["config"], data["page_table"].shape)[0]
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        mod.kernel_fn(data)
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = mod.kernel_fn(data)
    bad, worst = 0, ""
    for r in range(reps):
        fresh = R.generate_input(seed=61000 + 1000 * si + 1 + r, **kw)
        H._copy_into(data, fresh)
        flush.neg_()
        g.replay()
        torch.cuda.synchronize()
        ok, msg = R.check_implementation(data, R.collect(data, out))
        if not ok:
            bad, worst = bad + 1, msg
    ok_all &= bad == 0
    print(f"{'OK  ' if bad == 0 else 'FAIL'} {bad}/{reps} route={route} {shape}" + (f" | {worst[:160]}" if bad else ""), flush=True)
    del g
    torch.cuda.empty_cache()
print("ALL OK" if ok_all else "SOME FAILED")
