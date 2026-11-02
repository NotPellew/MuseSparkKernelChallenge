"""Exact model of hard3/hard3_pf's flat partition (attn_kernel<L, true, 0>) and its MAXSEG cap.

Ported from cand_hard3_pf.py: prefix sums S.cum (:4492-4512), virtual SEGK key space T = cum[B] + (B-1)*SEGK
(:4592-4593), CTA share cs = c*T/G, ce = (c+1)*T/G (64-bit, truncating; :4607-4608 and the fpart lane-0 copy
:4518-4519), virtual -> real map (vmap :4700-4708 / vmapg :4520-4527), and the segment list
`for (; b < B && cum[b] < ce && n < MAXSEG; ++b)` (:4753 / :4530; the B <= 32 ballot path :4561 is the same set).
A segment is one request's intersection with [cs, ce): a CTA's list has at most one entry per request, so
nseg <= B and B <= MAXSEG makes every list complete for every input.
Usage: python3 flat_partition_model.py
"""
SEGK = {1: 400, 8: 600}   # OKC_SEGK1 / OKC_SEGK8


def coverage(seq_lens, L, window, G, maxseg=64):
    B = len(seq_lens)
    n = [s + L - (max(0, s + 1 - window) if window else 0) for s in seq_lens]
    cum = [0]
    for x in n:
        cum.append(cum[-1] + x)
    sk = SEGK[L]
    T = cum[B] + (B - 1) * sk

    def vmap(v):   # last request whose virtual start cum[b] + b*SEGK <= v
        lo, hi = 0, B - 1
        while lo < hi:
            mid = (lo + hi + 1) >> 1
            if cum[mid] + mid * sk <= v:
                lo = mid
            else:
                hi = mid - 1
        return min(v - lo * sk, cum[lo + 1])

    got = [0] * B
    max_nseg = 0
    trunc_ctas = 0
    for c in range(G):
        cs, ce = vmap(c * T // G), vmap((c + 1) * T // G)
        if cs >= ce:
            continue
        b = 0
        while cum[b + 1] <= cs:
            b += 1
        want = 0
        k = 0
        while b < B and cum[b] < ce:
            if k < maxseg:
                got[b] += min(ce, cum[b + 1]) - max(cs, cum[b])
            k += 1
            b += 1
        max_nseg = max(max_nseg, k)
        trunc_ctas += k > maxseg
    lost = [n[i] - got[i] for i in range(B)]
    return sum(n), sum(got), lost, max_nseg, trunc_ctas


def report(name, seq_lens, L, window, G):
    tot, got, lost, mx, tc = coverage(seq_lens, L, window, G)
    bad = [(i, x) for i, x in enumerate(lost) if x]
    print(f"{name:44s} G={G:3d}: keys {tot:>10,d} covered {got:>10,d} lost {tot - got:>5d}; max segments per CTA {mx}; "
          f"CTAs over MAXSEG {tc}; requests losing keys {len(bad)}"
          + (f" ({bad[0][0]}..{bad[-1][0]})" if bad else ""))
    return tot - got


if __name__ == "__main__":
    LONG, SHORT = 131072, 16
    for G in (264, 140):   # H200: n_splits = 2 * 132 SMs / pairs; local RTX 5070 Ti: 2 * 70
        report("Kimi B128/q1: 64 x 131072 then 64 x 16", [LONG] * 64 + [SHORT] * 64, 1, 0, G)
        report("Kimi B256/q8: 128 x 131072 then 128 x 16", [LONG] * 128 + [SHORT] * 128, 8, 0, G)
        report("control B32/q1", [LONG] * 16 + [SHORT] * 16, 1, 0, G)
        report("control B32/q8", [LONG] * 16 + [SHORT] * 16, 8, 0, G)
        report("bound B64/q1: 1 x 8M then 63 x 0", [8_000_000] + [0] * 63, 1, 0, G)
        report("bound B65/q1: 1 x 8M then 64 x 0", [8_000_000] + [0] * 64, 1, 0, G)
        report("bound B65/q8: 1 x 8M then 64 x 0", [8_000_000] + [0] * 64, 8, 0, G)
