#!/usr/bin/env python3
"""Round 13: CPU emulation of M0d's fixed-order stream-K merge (out_m0d CUDA_SRC, -DOKC_DET=1) vs M0c's arrival-order
merge. CPU only, no torch / GPU needed for the protocol part; numpy float32 for the arithmetic.

    python3 -I serving/m0_20261103/tests/r13_analysis/det_merge_emulation.py [--quick]   # exit 0 = every check holds

A. Protocol, on exact Python ports of the kernel's stage assignment (wgs_prefix / wgs_stage_at / wgs_range / wgs_cta_of
   / wgs_split and wgs_phase's segment loop, job building as route()), for H200 (132 CTAs) and other SM90 grids, over
   the MoE board's routings at T = 1..384 (one kernel chunk), the box's hot / one-local / uniform inputs and adversarial
   job sets (one expert of 1..384 tokens, k single-token experts). Per phase and split unit it checks:
   - the slot every share computes (s0 == 0: its own CTA, else wgs_cta_of) is the CTA that truly holds stage 0;
   - the shares partition the unit's 16 stages in CTA order; exactly one share holds stage 0 (the first), one stage 15
     (the last); every other share is a MIDDLE share (s0 > 0, s1 < 16) whose CTA has no other segment in the phase
     and is the slot (first-stage CTA) of no split unit, so its own fixup slot is no red.add target in the phase;
   - the counter: sum of nst = 16, presence bits 2^(5 + k) distinct with 1 <= k <= 26 (no carry into or out of the
     5-bit stage field, no sign bit), the low 5 bits reach 16 only with the last share; phase B's designated finisher
     (the s0 == 0 share) exists exactly once;
   - the slot writes of a launch: every (phase, slot) is written by red.add only by its own unit's first / last share,
     by plain stores only by its own CTA's middle share, never both, and each middle slot at most once.
B. Order independence: for every distinct split-unit shape (K shares), FP32 partials (random magnitudes, exact
   cancellations, +-0, subnormals) merged under every arrival order (all K! for K <= 6, else 720 random ones, with the
   red.add order of the first / last share varied independently): M0c's merge (red.add in arrival order from +0, FTZ /
   RN as REDG.E.ADD.F32x4.FTZ.RN) and M0d's (first + last by red.add, then the middle slots from k = 1 up with
   add.rn.ftz.f32). M0d must give ONE bit pattern per shape and it must be one of M0c's possible results; with K = 2
   M0d must equal M0c bit for bit. Also the 2-operand identity (+0 + a) + b == (+0 + b) + a on special values.
"""
from __future__ import annotations

import collections
import importlib.util
import itertools
import json
import random
import sys
from pathlib import Path

import numpy as np

M0 = Path(__file__).resolve().parents[1].parent
REPO = M0.parents[1]
QUICK = "--quick" in sys.argv
WGS_CA = [112, 135, 140, 158, 173, 185, 200, 207]   # OKC_WGSA
WGS_CB = [100, 104, 115, 123, 132, 144, 156, 174]   # OKC_WGSB
UC = (80, 70)                                        # OKC_WGSU, OKC_WGSUB
SK_T, FT_T, MMAX, WGS_SLOTS, DETB = 8, 64, 384, 160, 5
REORD = True                                         # OKC_WGSREORD 1
DFIN = 2                                             # OKC_WGSDFIN 2: designated finisher in phase B only
U32 = 2 ** 32


def cost(pb, cnt):
    return (WGS_CB if pb else WGS_CA)[((cnt + 7) >> 3) - 1]


def jobs(counts):
    """route(): fat jobs (an expert with > SK_T tokens in FT_T chunks) first, then skinny ones; expert order within."""
    fat, skinny = [], []
    for tot in counts:
        if tot > SK_T:
            fat += [min(FT_T, tot - q * FT_T) for q in range((tot + FT_T - 1) // FT_T)]
        elif tot > 0:
            skinny.append(tot)
    return fat + skinny


def prefix(jc, pb):
    pre, acc = [], 0
    for c in jc:
        pre.append(acc)
        acc = (acc + ((cost(pb, c) * 16 + UC[pb]) << (4 if pb else 5))) % U32
    pre.append(acc)
    return pre, acc


def stage_at(jc, pre, pb, x):
    lo, hi = 0, len(jc)
    while hi - lo > 1:
        mid = (lo + hi) >> 1
        if pre[mid] <= x:
            lo = mid
        else:
            hi = mid
    cs = cost(pb, jc[lo])
    cu = 16 * cs + UC[pb]
    r = x - pre[lo]
    un = r // cu
    rem = r - un * cu
    st = 0 if rem < UC[pb] else min(15, (rem - UC[pb]) // cs)
    return (lo << (9 - pb)) + un * 16 + st


def cta_range(jc, pre, tot, pb, c, G):
    if not jc:
        return 0, 0
    g0 = stage_at(jc, pre, pb, (tot * c % U32) // G)
    g1 = (len(jc) << (9 - pb)) if c == G - 1 else stage_at(jc, pre, pb, (tot * (c + 1) % U32) // G)
    return g0, g1


def cta_of(jc, pre, tot, pb, s, G):
    """wgs_cta_of, line by line (u32 arithmetic as the CUDA)."""
    j = s >> (9 - pb)
    sj = s & ((1 << (9 - pb)) - 1)
    cs, U = cost(pb, jc[j]), UC[pb]
    xe = (pre[j] + (sj >> 4) * (16 * cs + U) + U + ((sj & 15) + 1) * cs) % U32
    c = ((xe - 1) * G) // tot
    c = min(c, G - 1)
    while c + 1 < G and (tot * (c + 1) % U32) // G < xe:
        c += 1
    while c > 0 and (tot * c % U32) // G >= xe:
        c -= 1
    return c


def split_at(pb, g0, g1):
    ue = ((g1 - 1) >> 4) << 4
    return ue if (REORD and pb == 0 and (g1 & 15) != 0 and ue > g0) else g0


def segments(jc, pre, tot, pb, c, G):
    """wgs_phase's loop for CTA c: [(u, s0, s1, slot)] in processing order."""
    g0, g1 = cta_range(jc, pre, tot, pb, c, G)
    out, gs, ge = [], split_at(pb, g0, g1), g1
    while True:
        if gs >= ge:
            sp = split_at(pb, g0, g1)
            if ge == g1 and sp > g0:
                gs, ge = g0, sp
            else:
                break
        u, s0 = gs >> 4, gs & 15
        s1 = min(16, s0 + (ge - gs))
        slot = -1 if s1 - s0 == 16 else (c if s0 == 0 else cta_of(jc, pre, tot, pb, u << 4, G))
        out.append((u, s0, s1, slot))
        gs += s1 - s0
    return out


def check_phase(jc, pb, G, stats, fail):
    pre, tot = prefix(jc, pb)
    assert tot * G < U32 or not jc, "tot * G must fit u32 (the kernel's claim)"
    holder = {}
    per_cta = {}
    units = collections.defaultdict(list)
    for c in range(G):
        segs = segments(jc, pre, tot, pb, c, G)
        per_cta[c] = segs
        g0, g1 = cta_range(jc, pre, tot, pb, c, G)
        for s in range(g0, g1):
            holder[s] = c
        for u, s0, s1, slot in segs:
            if slot >= 0:
                units[u].append((c, s0, s1, slot))
    n_st = len(jc) << (9 - pb)
    if sorted(holder) != list(range(n_st)):
        fail.append(f"pb{pb} G{G}: CTA ranges do not tile the {n_st} stages")
    slot_red = collections.defaultdict(set)   # slot -> units red.added into it
    slot_mid = collections.Counter()          # CTA slot -> middle stores into it
    first_slots = set()
    for u, shares in units.items():
        shares.sort()
        slots = {s[3] for s in shares}
        c_first = holder[u << 4]
        if slots != {c_first}:
            fail.append(f"pb{pb} G{G} unit {u}: shares use slots {slots}, stage 0 is held by CTA {c_first}")
            continue
        first_slots.add(c_first)
        stg = []
        for c, s0, s1, _ in shares:
            stg += list(range(s0, s1))
        if stg != list(range(16)):
            fail.append(f"pb{pb} G{G} unit {u}: shares do not partition the 16 stages: {[(c, s0, s1) for c, s0, s1, _ in shares]}")
        firsts = [s for s in shares if s[1] == 0]
        lasts = [s for s in shares if s[2] == 16]
        mids = [s for s in shares if s[1] > 0 and s[2] < 16]
        if len(firsts) != 1 or len(lasts) != 1 or firsts[0][0] != c_first or len(firsts) + len(lasts) + len(mids) != len(shares):
            fail.append(f"pb{pb} G{G} unit {u}: first / last / middle roles {len(firsts)} / {len(lasts)} / {len(mids)} of {len(shares)}")
        count, bits = 0, 0
        for c, s0, s1, slot in shares:
            k = c - slot
            if s0 > 0 and s1 < 16:   # middle
                if not 1 <= k <= 26:
                    fail.append(f"pb{pb} G{G} unit {u}: middle share k = {k} outside 1..26")
                if len(per_cta[c]) != 1:
                    fail.append(f"pb{pb} G{G} unit {u}: middle CTA {c} has {len(per_cta[c])} segments")
                bits += 1 << (DETB + k)
                slot_mid[c] += 1
                stats["max_k"] = max(stats["max_k"], k)
            else:
                slot_red[slot].add(u)
            count += s1 - s0
        if count != 16 or bits & 31 or bits >= 2 ** 31:
            fail.append(f"pb{pb} G{G} unit {u}: counter count {count} bits {bits:#x}")
        # every arrival prefix short of all shares stays below 16 on the low bits (distinct bits: no carry)
        word = 0
        for i, (c, s0, s1, slot) in enumerate(shares):
            word += (s1 - s0) + ((1 << (DETB + c - slot)) if (s0 > 0 and s1 < 16) else 0)
            if (word & 31) == 16 and i < len(shares) - 1:
                fail.append(f"pb{pb} G{G} unit {u}: count complete before the last share")
        if (word & 31) != 16 or (word >> DETB) != (bits >> DETB):
            fail.append(f"pb{pb} G{G} unit {u}: final counter word {word:#x}")
        if pb == 1 and DFIN & 2:
            df = [s for s in shares if s[1] == 0]
            if len(df) != 1:
                fail.append(f"pb{pb} G{G} unit {u}: {len(df)} designated finishers")
        stats["K"][len(shares)] += 1
        stats["mid_units"] += bool(mids)
    for c, n in slot_mid.items():
        if n > 1 or c in slot_red or c in first_slots:
            fail.append(f"pb{pb} G{G}: CTA {c}'s slot: {n} middle stores, red.add target of units {slot_red.get(c)}, "
                        f"first-stage CTA {c in first_slots}")
    for slot, us in slot_red.items():
        if len(us) != 1:
            fail.append(f"pb{pb} G{G}: slot {slot} is the red.add target of units {sorted(us)}")
    return units


_REF = []


def board_counts(t, seed, dist):
    import torch
    if not _REF:
        sys.path.insert(0, str(REPO / "problems/moe_w4a16"))   # reference.py imports its sibling checks.py / nvfp4.py
        spec = importlib.util.spec_from_file_location("moe_board_ref", REPO / "problems/moe_w4a16/reference.py")
        ref = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ref)
        _REF.append(ref)
    d = _REF[0].generate_input(t, "ep8", seed=seed, dist=dist, device="cpu")
    ids = d["topk_ids"].flatten()
    loc = ids[(ids >= 0) & (ids < 32)]
    return torch.bincount(loc, minlength=32).tolist()


def inventories(quick):
    """(label, T, local expert counts) for the protocol checks."""
    inv = []
    ts = (1, 2, 4, 8, 16, 32, 64, 128, 256, 384)
    for t in ts:
        for k in range(4 if quick else 12):
            dist = "skewed" if k % 2 else "normal"
            inv.append((f"board {dist} seed {1000 + k}", t, board_counts(t, 1000 + k, dist)))
    for t in (1, 4, 8, 16, 32, 64, 128, 256, 384):   # the box's hot_input: one local expert with every token
        inv.append(("hot (one expert x T)", t, [t] + [0] * 31))
    rng = random.Random(7)
    for t in ts:   # one_local / uniform-like: about one local route per token, spread over random experts
        c = [0] * 32
        for _ in range(t):
            c[rng.randrange(32)] += 1
        inv.append(("one local route per token", t, c))
    for n in range(1, 33):   # n single-token experts (the T = 1..8 decode regime at its extremes)
        inv.append((f"{n} single-token experts", n, [1] * n + [0] * (32 - n)))
    for cnt in list(range(1, 65)) + [96, 128, 192, 256, 320, 384]:   # one expert of cnt tokens
        inv.append((f"one expert of {cnt}", cnt, [cnt] + [0] * 31))
    return inv


# ---------------------------------------------------------------------------------------------- B. arithmetic
F32_MIN_NORMAL = np.float32(2.0 ** -126)


def ftz(x):
    x = np.asarray(x, dtype=np.float32).copy()
    sub = (x != 0) & (np.abs(x) < F32_MIN_NORMAL)
    x[sub] = np.copysign(np.float32(0), x[sub])
    return x


def add_ftz_rn(a, b):
    """REDG.E.ADD.F32...FTZ.RN / add.rn.ftz.f32: subnormal inputs and result flushed (sign kept), round to nearest even."""
    with np.errstate(over="ignore", invalid="ignore"):
        return ftz(ftz(a) + ftz(b))


def bits(x):
    return np.asarray(x, dtype=np.float32).view(np.uint32)


def bf16(x):
    """round-to-nearest-even FP32 -> BF16 (as __float2bfloat16_rn), returned as the 16-bit pattern."""
    u = bits(x).astype(np.uint64)
    r = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint32)
    nan = np.isnan(np.asarray(x, dtype=np.float32))
    r[nan] = 0x7FC0
    return r


def partials(K, n, rng):
    """K shares' FP32 partials of one tile: mixed magnitudes, exact cancellations, signed zeros, subnormals."""
    scale = np.float32(2.0) ** rng.integers(-8, 8, size=(K, 1)).astype(np.float32)
    p = (rng.standard_normal((K, n)).astype(np.float32) * scale).astype(np.float32)
    p[:, : n // 16] *= np.float32(2.0 ** -120)                     # around the FP32 subnormal boundary
    p[0, n // 16: n // 8] = -p[-1, n // 16: n // 8]                 # exact cancellations first vs last
    p[:, n // 8: n // 8 + 8] = np.float32(-0.0)
    p[1 % K, n // 8 + 8: n // 8 + 16] = np.float32(2.0 ** -140)    # subnormal inputs
    return p


def m0c_merge(p, order):
    s = np.zeros(p.shape[1], dtype=np.float32)   # the zeroed slot (+0)
    for k in order:
        s = add_ftz_rn(s, p[k])
    return s


def m0d_merge(p, red_order, K):
    """first + last by red.add (in red_order, either way) onto +0, then the middles k = 1 .. K-2 in k order."""
    s = np.zeros(p.shape[1], dtype=np.float32)
    for k in red_order:
        s = add_ftz_rn(s, p[k])
    for k in range(1, K - 1):
        s = add_ftz_rn(s, p[k])
    return s


def arithmetic(Ks, fail, rng):
    rows = []
    for K in Ks:
        p = partials(K, 4096, rng)
        orders = list(itertools.permutations(range(K))) if K <= 6 else [tuple(rng.permutation(K)) for _ in range(720)]
        orders += [(0, K - 1, *range(1, K - 1)), (K - 1, 0, *range(1, K - 1))]   # the M0c orders M0d reproduces
        c_res, d_res = set(), set()
        c_out = set()
        for order in orders:
            c = m0c_merge(p, order)
            c_res.add(bits(c).tobytes())
            c_out.add(bf16(c).tobytes())
            # the red.add order of first (0) and last (K - 1) follows this arrival order
            red = [k for k in order if k in (0, K - 1)]
            d_res.add(bits(m0d_merge(p, red, K)).tobytes())
        d = m0d_merge(p, [0, K - 1], K)
        in_c = bits(d).tobytes() in c_res
        if len(d_res) != 1:
            fail.append(f"K={K}: M0d gave {len(d_res)} distinct results over {len(orders)} arrival orders")
        if not in_c:
            fail.append(f"K={K}: M0d's result is not one of M0c's possible results")
        if K == 2 and c_res != d_res:
            fail.append("K=2: M0d differs from M0c")
        ref = m0c_merge(p, list(range(K)))
        diff_bf16 = max((np.count_nonzero(np.frombuffer(o, dtype=np.uint32) != bf16(ref)) for o in c_out), default=0)
        rows.append({"K": K, "orders": len(orders), "m0c_distinct_fp32": len(c_res), "m0c_distinct_bf16": len(c_out),
                     "m0c_worst_bf16_elements_differing": int(diff_bf16), "m0d_distinct_fp32": len(d_res),
                     "m0d_in_m0c_set": in_c})
    # the 2-operand identity on special values (FTZ / RN): (+0 + a) + b == (+0 + b) + a
    sp = np.array([0.0, -0.0, 2.0 ** -149, -(2.0 ** -149), 2.0 ** -127, 2.0 ** -126, -(2.0 ** -126), 1.0, -1.0, 3.4e38, -3.4e38,
                   np.inf, -np.inf, 1.5, -1.5, 2.0 ** 24, -(2.0 ** 24) + 1], dtype=np.float32)
    a, b = np.meshgrid(sp, sp)
    a, b = a.ravel(), b.ravel()
    rnd = rng.standard_normal(200000).astype(np.float32) * np.float32(2.0) ** rng.integers(-130, 120, 200000).astype(np.float32)
    rnd2 = rng.standard_normal(200000).astype(np.float32) * np.float32(2.0) ** rng.integers(-130, 120, 200000).astype(np.float32)
    a, b = np.concatenate([a, rnd]), np.concatenate([b, rnd2])
    z = np.zeros_like(a)
    l, r = add_ftz_rn(add_ftz_rn(z, a), b), add_ftz_rn(add_ftz_rn(z, b), a)
    same = (bits(l) == bits(r)) | (np.isnan(l) & np.isnan(r))
    if not same.all():
        fail.append(f"2-operand identity fails on {int((~same).sum())} pairs")
    return rows, int(len(a))


def main() -> int:
    fail, out = [], {"grids": {}, "arith": None}
    grids = (132,) if QUICK else (132, 114, 78, 144, 159)
    inv = inventories(QUICK)
    for G in grids:
        stats = {"K": collections.Counter(), "max_k": 0, "mid_units": 0, "launches": 0}
        per_t = collections.defaultdict(lambda: {"units": 0, "mid_units": 0, "max_K": 0, "launches": 0, "mid_per_launch": []})
        for label, t, counts in inv:
            jc = jobs(counts)
            if not jc or t > MMAX:
                continue
            stats["launches"] += 1
            before = (sum(stats["K"].values()), stats["mid_units"])
            kmax = 0
            for pb in (0, 1):
                units = check_phase(jc, pb, G, stats, fail)
                kmax = max([kmax] + [len(v) for v in units.values()])
            row = per_t[f"{label.split()[0]} T{t}"]
            row["units"] += sum(stats["K"].values()) - before[0]
            row["mid_units"] += stats["mid_units"] - before[1]
            row["max_K"] = max(row["max_K"], kmax)
            row["launches"] += 1
            row["mid_per_launch"].append(stats["mid_units"] - before[1])
        out["grids"][G] = {"launches": stats["launches"], "split_units_by_K": dict(sorted(stats["K"].items())),
                           "units_with_middle_shares": stats["mid_units"], "max_middle_k": stats["max_k"],
                           "per_input_kind_and_T": {k: {**v, "mid_per_launch_median": sorted(v["mid_per_launch"])[len(v["mid_per_launch"]) // 2]}
                                                    for k, v in sorted(per_t.items())}}
        if G == 132:
            for k in ("board T1", "board T8", "board T32", "board T128", "board T256", "hot T8", "hot T128", "hot T256"):
                v = out["grids"][G]["per_input_kind_and_T"].get(k)
                if v:
                    print(f"A. grid 132 {k}: {v['launches']} launches, units with middle shares per launch median "
                          f"{v['mid_per_launch_median']} (max {max(v['mid_per_launch'])}), max shares per unit {v['max_K']}", flush=True)
        print(f"A. grid {G}: {stats['launches']} launches, split units by share count {dict(sorted(stats['K'].items()))}, "
              f"units with middle shares {stats['mid_units']}, max middle k {stats['max_k']}", flush=True)
    rng = np.random.default_rng(13)
    rows, npairs = arithmetic(range(2, 10), fail, rng)
    out["arith"] = {"rows": rows, "two_operand_pairs": npairs}
    for r in rows:
        print(f"B. K={r['K']}: {r['orders']} arrival orders: M0c {r['m0c_distinct_fp32']} distinct FP32 sums "
              f"({r['m0c_distinct_bf16']} distinct after BF16 rounding, worst {r['m0c_worst_bf16_elements_differing']} of 4096 "
              f"elements), M0d {r['m0d_distinct_fp32']} (one of M0c's: {r['m0d_in_m0c_set']})", flush=True)
    print(f"B. 2-operand identity (+0 + a) + b == (+0 + b) + a under FTZ / RN: {npairs} pairs incl. +-0, subnormals, "
          f"+-inf, +-max", flush=True)
    out["problems"] = fail
    dest = M0 / "tests/out" / ("r13_det_merge_emulation_quick.json" if QUICK else "r13_det_merge_emulation.json")
    dest.write_text(json.dumps(out, indent=1))
    for f in fail[:20]:
        print("PROBLEM", f)
    print(f"DET_MERGE_EMULATION {'OK' if not fail else 'FAIL'} ({len(fail)} problems); written {dest}")
    return 0 if not fail else 1


if __name__ == "__main__":
    sys.exit(main())
