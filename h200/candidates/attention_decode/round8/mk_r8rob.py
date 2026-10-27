"""Round-8 robustness lab CHECK file (never submit): cand_r8_frozen_a.py byte-identical + an appended import-time lab
(sm_90 only) timing the full-verify B16/B32 routes over 8 synthetic seeds each: the board route (FA3 h128 ns16 / ns8),
FA3 h128 at other split counts (0 = FA3's own heuristic) and WV8 25089 (already built by the frozen file), cold-L2
graph replay. Motivation: R8-2 measured the board's h128 ns8 at 455 us on one B32 seed (299-301 on others).
usage: python dev/r8ad/mk_r8rob.py <out.py>"""
import hashlib
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
base_p = os.path.join(ROOT, "problems/attention_decode/cand_r8_frozen_a.py")
out_p = sys.argv[1]
base = open(base_p).read()
assert hashlib.md5(base.encode()).hexdigest() == "f465fa9689cd90825446d037fc57ab10", "frozen_a changed"
tail = r'''

# ======== appended (CHECK ONLY, never submit): round-8 robustness lab -- full verify B16/B32 routes over 8 seeds
# Everything above is cand_r8_frozen_a.py, unchanged. On sm_90 only, at import: per seed, the board route (kernel_fn),
# FA3 h128 at several num_splits (0 = FA3's heuristic) and WV8 25089, cold L2 (512 MB read before every replay),
# CUDA-graph replay, median of 15. One self-check per config on the first seed. Nothing here is used by kernel_fn.
LAB_RB_BUDGET_S = 240.0
_RB_PLAN = [(32, (0, 4, 8, 12, 16, 24), (16, 24)), (16, (0, 8, 12, 16, 24, 32), (33,))]
_RB_SEEDS = 8


def _lab_rob(budget=LAB_RB_BUDGET_S):
    t0 = time.time()
    dev = torch.device("cuda", torch.cuda.current_device())
    flush = torch.empty(512 * 2**20 // 4, dtype=torch.float32, device=dev)
    tiny = torch.zeros(1, device=dev)
    print(f"LAB rb empty={_graph_time(lambda: tiny.add_(1), flush):.2f} us", flush=True)
    for batch, nss, wvs in _RB_PLAN:
        summ = {}
        for si in range(_RB_SEEDS):
            if time.time() - t0 > budget:
                print(f"LAB rb fB{batch} seed {si}: budget", flush=True)
                break
            try:
                data = _synth(batch, 8, False, dev, seed=900 + 37 * si)
                seq = data["seq_lens"].float()
                board = _choice(data["config"], data["page_table"].shape)
                cfgs = [("board:" + _fmt(board), lambda: kernel_fn(data))]
                cfgs += [(f"h128/ns{ns}", (lambda ns=ns: _run_h128(data, (ns, None)))) for ns in nss]
                if _wv8_module() is not None:
                    cfgs += [(f"wv8/s{s}/v25089", (lambda s=s: _run_wv8(data, (s, 25089)))) for s in wvs]
                res = []
                for name, fn in cfgs:
                    try:
                        if si == 0:
                            out = fn()
                            torch.cuda.synchronize()
                            err, _ = _self_check(data, out, sorted({0, batch - 1}), qf8=True)
                            name = name + f"(err={err:.3g})"
                        t = _graph_time(fn, flush)
                        res.append((name, t))
                        summ.setdefault(name.split("(")[0], []).append(t)
                    except Exception as e:  # noqa: BLE001
                        print(f"LAB rb fB{batch} {name} failed: {type(e).__name__}: {str(e)[:160]}", flush=True)
                        torch.cuda.synchronize()
                print(f"LAB rb fB{batch} seed{si} seq min/mean/max {int(seq.min())}/{int(seq.mean())}/{int(seq.max())} | "
                      + " ".join(f"{n}={t:.2f}" for n, t in res), flush=True)
                del data
                torch.cuda.empty_cache()
            except Exception as e:  # noqa: BLE001
                print(f"LAB rb fB{batch} seed {si} failed: {type(e).__name__}: {str(e)[:200]}", flush=True)
                torch.cuda.synchronize()
        print(f"LAB rb SUMMARY fB{batch} (min / median / max over seeds) | " + " ".join(
            f"{n}={min(v):.1f}/{sorted(v)[len(v) // 2]:.1f}/{max(v):.1f}" for n, v in summ.items()), flush=True)
    del flush
    torch.cuda.empty_cache()
    print(f"LAB rb done {time.time() - t0:.1f}s", flush=True)


if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 9:
    try:
        _lab_rob()
    except Exception as _e:  # noqa: BLE001
        print(f"LAB rb failed: {type(_e).__name__}: {str(_e)[:300]}", flush=True)
'''
src = base.rstrip("\n") + "\n" + tail
src = src.replace("# okc: problem=muse_attention_decode\n",
                  "# okc: problem=muse_attention_decode\n# r8 ROBUSTNESS LAB CHECK FILE (never submit): cand_r8_frozen_a.py + import-time full-verify seed sweep\n", 1)
open(out_p, "w").write(src)
print(f"wrote {out_p}: {len(src.splitlines())} lines")
