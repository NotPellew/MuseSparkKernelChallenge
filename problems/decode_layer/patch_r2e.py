"""Sweep fixes after check A (537aa7593d2d4c14) on top of a patch_r2d.py output:
- representative MoE load: each synthetic sweep input gets local_start = the 32-expert range its own routing sends the
  most pairs to (as the judge's case_fields does), so the MoE knobs are judged on a judge-like expert load (check A's
  synthetic T=32 MoE stage was 64 us vs ~150 us in the judge's profile);
- the attention-phase prefetch (pfa_s/pfa_f/pfa_r) lost on all 12 shapes in check A: no longer swept.
usage: python patch_r2e.py <in.py> <out.py>"""
import sys

src, out = sys.argv[1], sys.argv[2]
s = open(src).read()


def rep(old, new, count=1):
    global s
    assert s.count(old) == count, (s.count(old), old[:80])
    s = s.replace(old, new)


rep("""            data = _synthetic_input(batch, q_len, 80000, layer, dev, seed=b + (layer == "full"))
            ref = _snapshot(data, state, dict(SAFE_PLAN))
""", """            data = _synthetic_input(batch, q_len, 80000, layer, dev, seed=b + (layer == "full"))
            ref = _snapshot(data, state, dict(SAFE_PLAN))
            # this GPU's 32 experts = the range the input's routing sends the most pairs to (judge: case_fields)
            pairs = torch.bincount((ref[2].long() // LOCAL_EXPERTS).flatten(), minlength=N_EXPERTS // LOCAL_EXPERTS)
            busiest = int(pairs.argmax())
            data["local_start"].fill_(LOCAL_EXPERTS * busiest)
            ref = _snapshot(data, state, dict(SAFE_PLAN))
            nloc = int(((ref[2].long() // LOCAL_EXPERTS) == busiest).sum())
            ndis = int(torch.unique(ref[2][(ref[2].long() // LOCAL_EXPERTS) == busiest]).numel())
""")
rep("""            row = [f"T{T}{layer[0]}"]""", """            row = [f"T{T}{layer[0]} ls{LOCAL_EXPERTS * busiest} r{nloc} e{ndis}"]""")
rep("""        alts += [("pfa_s", 0.0), ("pfa_s", 0.25), ("pfa_s", 0.5), ("pfa_r", 1)]
""", "")
rep("""        alts += [("pfa_f", 0.0), ("pfa_f", 0.25), ("pfa_r", 1)]
""", "")
open(out, "w").write(s)
print("wrote", out)
