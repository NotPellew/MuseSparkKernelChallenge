#!/usr/bin/env python3
"""XP2 v2 CPU reference (v2: bound re-derived with BF16 unit roundoff 2^-8, per-case exponent term, midpoint scenario; v1 bound kept only as a regression): scenarios, FP64 reference, pre-registered error bound, a lane-by-lane numpy model of xp2_kernels.cu, selftest.

  python3 xp2_ref.py --selftest        CPU only (numpy). Proves, before any hardware data:
    1. the real-arithmetic identity (FP64 online softmax, grouping 1 vs 2, equals the exact softmax);
    2. the PTX fragment layouts used by the kernel (mma.m16n8k16 A/B/C, ldmatrix.x4.trans) round-trip, and the kernel's lane /
       address formulas produce the right A = V^T fragments;
    3. a lane-by-lane model of BOTH arms (same code structure as the kernel: scores -> quad max -> alpha routing via shuffles ->
       BF16 P -> mma -> BF16(u/l)) meets the pre-registered bound on every scenario, NB = 1,2,4,8;
    4. the check has teeth: 6 injected bugs are each caught by the same bound.
The bound (TAU) is written down here BEFORE any hardware run and hashed in XP2_PREREG.md. Model != hardware: ex2.approx and the
tensor-core accumulation differ from float64/float32 numpy; the GPU result is checked with the SAME function and bound.
"""
from __future__ import annotations

import sys
import numpy as np

KEYS, D = 64, 64
C32 = np.float32(1.4426950408889634)
LANE = np.arange(32)
GG, TT = LANE >> 2, LANE & 3
F32, F64 = np.float32, np.float64


# ------------------------------------------------------------------------------------------------ bf16 + bound
def bf16_round(x):
    """round-to-nearest-even float32 -> bfloat16 value (returned as float32). inf/nan pass through."""
    x = np.asarray(x, dtype=F32)
    b = x.view(np.uint32).astype(np.uint64)
    finite = np.isfinite(x)
    lsb = (b >> 16) & 1
    r = ((b + 0x7FFF + lsb) >> 16) << 16
    out = np.where(finite, r, b).astype(np.uint32).view(F32)
    return out


def bf16_bits(x):
    return (np.asarray(bf16_round(x), dtype=F32).view(np.uint32) >> 16).astype(np.uint32)


U_BF16 = 2.0 ** -8      # BF16 round-to-nearest unit roundoff: 8 significand bits (7 stored + implicit) => relative error <= 2^-8


def tau_v1(K: int) -> float:
    """v1 bound, WRONG (used 2^-9 for each BF16 rounding). Kept ONLY so the selftest can show the midpoint counterexample breaks it."""
    return 2.0 ** -8 + 2.0 ** -16 + 4.0 * K * 2.0 ** -24 + (K / 64.0) * 2.0 ** -20


def tau(K: int, mabs: float = 0.0) -> float:
    """v2 a-priori per-element bound |out - ref| <= tau * cond, cond = sum p|V| / sum p (>= |ref|). Derivation (first order made exact where cheap):
       P rounding:      each BF16(p_j) = p_j (1+d_j), |d_j| <= u = 2^-8   => |u~ - u| / l <= u * cond
       output rounding: out = RN(u~/l): |out - u~/l| <= u |u~/l| <= u (1+u) cond   => together (2u + u^2) cond   [midpoint counterexample: error/cond 0.0052 < 2u+u^2 = 0.0078]
       2^-15           p^ vs p: ex2.approx.ftz relative error <= 2^-22 (p, alpha), l is the sum of the unrounded p^ (ratio u~/l keeps its own p^), generous slack
       ln2 * 2^-22 * (log2e*M + 128) * (K/64)   exponent-argument rounding: fma(s, C, -mc), mn*C and (m-mn)*C are each rounded in FP32 (2^-24 relative to
                       their magnitude <= log2e*M + 128 with M = max |logit| of the case, plus C's own 2^-25 error); the common error of one update cancels in u/l
                       but NOT across updates, whose relative weights then differ; at most K/64 updates (G1 has K/64, G2 half) => linear sum
       4 K 2^-24       FP32 accumulation of u (tensor core, products exact, accumulation allowed 2x its 2^-23 truncation per add) and of l over K keys
       (K/64) 2^-20    alpha multiply rounding + ex2.approx of alpha per rescale
       UNPROVED ASSUMPTION (stated, not hidden): the tensor-core accumulator adds with at most 2^-23 relative truncation per addition."""
    ln2 = 0.6931471805599453
    return ((2 * U_BF16 + U_BF16 ** 2) + 2.0 ** -15 + ln2 * 2.0 ** -22 * (1.4426950408889634 * mabs + 128.0) * (K / 64.0)
            + 4.0 * K * 2.0 ** -24 + (K / 64.0) * 2.0 ** -20)


# ------------------------------------------------------------------------------------------------ scenarios
SCENARIOS = ["equal", "contrast", "outlier", "cancel", "extreme", "random", "midpoint"]


def gen_launch(scn: str, QG: int, li: int, rng):
    """one launch's ring: S (2,QG,64) float32 raw logits, V (2,64,64) bf16-valued float32."""
    rows = np.arange(QG)
    rowoff = np.linspace(-3.0, 3.0, QG)[None, :, None]
    V = bf16_round(rng.standard_normal((2, KEYS, D)).astype(F32))
    if scn == "equal":                  # every tile of every row has the SAME max (3.0), at a row/tile dependent key
        S = rng.uniform(-2.0, 2.0, (2, QG, KEYS))
        for sl in range(2):
            S[sl, rows, (rows * 7 + sl * 13 + li * 5) % KEYS] = 3.0
    elif scn == "contrast":             # maxima differ by ~20-30 between the two tiles; direction flips with the launch
        S = rng.standard_normal((2, QG, KEYS)) + rowoff
        if li % 2 == 0:
            S[1] += 20.0 + 0.3 * rows[:, None]
        else:
            S[0] += 25.0 + 0.2 * rows[:, None]
            S[1] -= 5.0
    elif scn == "outlier":              # one-key outliers (+70..+85) in single tiles, plus a -300 floor value
        S = rng.standard_normal((2, QG, KEYS))
        if li == 2:
            S[1, rows, (rows * 3) % KEYS] = 70.0 + 0.2 * rows
        if li == 5:
            S[0, rows, (rows * 5) % KEYS] = 85.0
        if li == 1:
            S[:, rows, (rows * 11) % KEYS] = -300.0
    elif scn == "cancel":               # equal scores per row, V rows +x / -x pairs: u cancels, cond stays O(1)
        S = np.broadcast_to(0.1 * rows[None, :, None], (2, QG, KEYS)).copy()
        x = bf16_round(rng.standard_normal((2, KEYS // 2, D)).astype(F32))
        V = np.zeros((2, KEYS, D), F32)
        V[:, 0::2] = x
        V[:, 1::2] = -x
    elif scn == "extreme":              # max jumps of +-1000: alpha underflows to 0, p of the small tile flushes to 0
        S = rng.standard_normal((2, QG, KEYS))
        if li % 2 == 0:
            S[1] += 1000.0
        else:
            S[0] += 1000.0
            S[1] -= 1000.0
    elif scn == "random":
        S = 3.0 * rng.standard_normal((2, QG, KEYS))
    elif scn == "midpoint":             # BF16 rounding adversary (Sol review F2): p = 0.5019532 sits just above the BF16 midpoint 0.501953125 between
        #                                 0.5 and 0.50390625, so every p rounds UP by 2^-8; V = 1.5 (exact BF16) so the exact output is 1.5 and the output
        #                                 rounding also lands on the worst side (1.5078125). One key at logit 0 (the max) in the first tile of the first launch.
        S = np.full((2, QG, KEYS), float(np.float32(np.log(np.float32(0.5019532)))), dtype=np.float64)
        if li == 0:
            S[0, :, 0] = 0.0
        V = np.full((2, KEYS, D), 1.5, F32)
    else:
        raise ValueError(scn)
    return S.astype(F32), V.astype(F32)


CHAINS = {"A": [2] * 8, "B": [3, 1, 2, 5]}      # nt per launch; state carried between launches


def make_case(scn: str, QG: int, chain: str, seed: int):
    rng = np.random.default_rng(seed)
    return [(*gen_launch(scn, QG, li, rng), nt) for li, nt in enumerate(CHAINS[chain])]


def tile_sequence(launches):
    """the tiles the kernel consumes, in order: tile t of a launch uses ring slot t & 1."""
    Ss, Vs = [], []
    for S, V, nt in launches:
        for t in range(nt):
            Ss.append(S[t & 1])
            Vs.append(V[t & 1])
    return np.concatenate(Ss, axis=1).astype(F64), np.concatenate(Vs, axis=0).astype(F64)      # (QG,K), (K,D)


def ref_fp64(launches):
    S, V = tile_sequence(launches)
    M = S.max(axis=1, keepdims=True)
    P = np.exp(S - M)
    den = P.sum(axis=1, keepdims=True)
    return (P @ V) / den, (P @ np.abs(V)) / den, S.shape[1]


def tau_for(launches) -> float:
    S, _ = tile_sequence(launches)
    return tau(S.shape[1], float(np.max(np.abs(S))))


def check_against_ref(out, launches, label="", scale=1.0):
    """out: (QG,64) float32 (BF16 values). Returns (ok, max err/(tau*cond), detail)."""
    ref, cond, K = ref_fp64(launches)
    t = tau_for(launches) * scale
    out64 = np.asarray(out, dtype=F64)
    if not np.all(np.isfinite(out64)):
        return False, np.inf, f"{label}: non-finite output"
    if not np.array_equal(bf16_round(np.asarray(out, F32)), np.asarray(out, F32)):
        return False, np.inf, f"{label}: output is not BF16-representable"
    err = np.abs(out64 - ref)
    lim = t * cond
    zero = cond == 0
    bad = (err > lim) | (zero & (out64 != 0))
    ratio = float(np.max(np.where(zero, 0.0, err / np.where(zero, 1.0, lim))))
    return (not bad.any()), ratio, f"{label}: K={K} tau={t:.3e} max err/(tau*cond)={ratio:.3f} violations={int(bad.sum())}"


# ------------------------------------------------------------------------------------------------ math identity (FP64)
def online_fp64(s, v, grouping):
    """one query: s (K,), v (K,D). grouping 1 = per tile (64 keys) updates, 2 = per pair of tiles. FP64, natural exp."""
    m, l, u = -np.inf, 0.0, np.zeros(v.shape[1])
    ntile = len(s) // KEYS
    step = grouping
    for t0 in range(0, ntile, step):
        sl = slice(t0 * KEYS, min(ntile, t0 + step) * KEYS)
        mn = max(m, s[sl].max())
        a = np.exp(m - mn)
        p = np.exp(s[sl] - mn)
        l = a * l + p.sum()
        u = a * u + p @ v[sl]
        m = mn
    return u / l


# ------------------------------------------------------------------------------------------------ PTX fragment models
def mma_model(c, a, b0, b1):
    """D = C + A*B for m16n8k16 (bf16 inputs as values, fp32 accumulate). a:[32,4,2] (reg,elem) b0,b1:[32,2] c:[32,4].
    Layout per PTX ISA: A row-major 16x16: a[r][j]: row g+8*(r&1), col 2t+j+8*(r>>1); B col 16x8: b0: k=2t+j, n=g; b1: k=2t+j+8;
    C/D 16x8: c[i]: row g+8*(i>>1), col 2t+(i&1)."""
    A = np.zeros((16, 16), F64)
    B = np.zeros((16, 8), F64)
    Cm = np.zeros((16, 8), F64)
    for ln in range(32):
        g, t = ln >> 2, ln & 3
        for r in range(4):
            for j in range(2):
                A[g + 8 * (r & 1), 2 * t + j + 8 * (r >> 1)] = a[ln, r, j]
        for j in range(2):
            B[2 * t + j, g] = b0[ln, j]
            B[2 * t + j + 8, g] = b1[ln, j]
        for i in range(4):
            Cm[g + 8 * (i >> 1), 2 * t + (i & 1)] = c[ln, i]
    Dm = (Cm + A @ B).astype(F32)
    d = np.zeros((32, 4), F32)
    for ln in range(32):
        g, t = ln >> 2, ln & 3
        for i in range(4):
            d[ln, i] = Dm[g + 8 * (i >> 1), 2 * t + (i & 1)]
    return d


def ldmatrix_x4_trans_model(smemV, lane_key, lane_dcol):
    """smemV: (64 keys, 64 d) values. Lane L supplies the address of stored row (lane_key[L], lane_dcol[L]..+7); matrices 0..3 take
    rows from lanes 8i..8i+7. .trans: thread T gets, per matrix, the elements [2*(T%4)+j][T//4] of the stored 8x8 block."""
    out = np.zeros((32, 4, 2), F32)
    for mi in range(4):
        blk = np.stack([smemV[lane_key[8 * mi + r], lane_dcol[8 * mi + r]: lane_dcol[8 * mi + r] + 8] for r in range(8)])
        for T in range(32):
            for j in range(2):
                out[T, mi, j] = blk[2 * (T & 3) + j, T >> 2]
    return out


def kernel_lane_addr(kb, mt):
    """the kernel's ldmatrix row address for (kb, mt): key row and d column, per lane (mirrors xp2_kernels.cu Warp::pv/init_consts)."""
    key = kb * 16 + (LANE & 7) + ((LANE >> 4) & 1) * 8
    dcol = mt * 16 + ((LANE >> 3) & 1) * 8
    return key, dcol


def layout_selftest():
    rng = np.random.default_rng(7)
    # (a) A fragment of V^T from the kernel's ldmatrix addressing must equal the PTX A layout of the matrix V^T
    V = bf16_round(rng.standard_normal((64, 64)).astype(F32))
    for kb in range(4):
        for mt in range(4):
            key, dcol = kernel_lane_addr(kb, mt)
            got = ldmatrix_x4_trans_model(V, key, dcol)
            At = V.T[mt * 16: mt * 16 + 16, kb * 16: kb * 16 + 16]          # A[m=d][k=key]
            for ln in range(32):
                g, t = ln >> 2, ln & 3
                for r in range(4):
                    for j in range(2):
                        want = At[g + 8 * (r & 1), 2 * t + j + 8 * (r >> 1)]
                        assert got[ln, r, j] == want, ("ldmatrix A frag", kb, mt, ln, r, j)
    # (b) mma model == dense matmul once fragments are filled per the layout (P^T as B: b0 keys 2t+j, b1 +8; n = query = g)
    P = bf16_round(rng.standard_normal((8, 16)).astype(F32))                  # P[q][key]
    A = bf16_round(rng.standard_normal((16, 16)).astype(F32))
    a = np.zeros((32, 4, 2), F32)
    for ln in range(32):
        g, t = ln >> 2, ln & 3
        for r in range(4):
            for j in range(2):
                a[ln, r, j] = A[g + 8 * (r & 1), 2 * t + j + 8 * (r >> 1)]
    b0 = np.stack([[P[g, 2 * t + j] for j in range(2)] for g, t in zip(GG, TT)]).astype(F32)
    b1 = np.stack([[P[g, 2 * t + j + 8] for j in range(2)] for g, t in zip(GG, TT)]).astype(F32)
    d = mma_model(np.zeros((32, 4), F32), a, b0, b1)
    want = A.astype(F64) @ P.T.astype(F64)                                     # (16 m, 8 n)
    for ln in range(32):
        g, t = ln >> 2, ln & 3
        for i in range(4):
            assert abs(d[ln, i] - want[g + 8 * (i >> 1), 2 * t + (i & 1)]) < 1e-4
    # (c) shuffle routing: alpha of query q (held by quad g=q) reaches the lane owning column q of C
    for t in range(4):
        for k, srcq in enumerate((2 * t, 2 * t + 1)):
            src = 8 * t + 4 * k
            assert GG[src] == srcq
    return True


# ------------------------------------------------------------------------------------------------ lane model of the kernel
class WarpModel:
    def __init__(self, NB, G, wg, bug=None):
        self.NB, self.G, self.wg, self.bug = NB, G, wg, bug
        self.m = [np.full(32, -np.inf, F32) for _ in range(NB)]
        self.l = [np.zeros(32, F32) for _ in range(NB)]
        self.acc = [[np.zeros((32, 4), F32) for _ in range(NB)] for _ in range(4)]
        kb = np.arange(4)
        self.cols = np.stack([np.concatenate([[k * 16 + 2 * t, k * 16 + 2 * t + 1, k * 16 + 8 + 2 * t, k * 16 + 8 + 2 * t + 1]
                                              for k in kb]) for t in TT])             # (32,16)

    def load_scores(self, Sslot):
        out = []
        for nb in range(self.NB):
            rows = self.wg * 8 * self.NB + nb * 8 + GG
            out.append(Sslot[rows[:, None], self.cols].astype(F32))
        return out

    @staticmethod
    def quad_max(x):
        x = np.maximum(x, x[LANE ^ 1])
        return np.maximum(x, x[LANE ^ 2])

    @staticmethod
    def probs(s, mc, ls, first):
        x = (s.astype(F64) * F64(C32) - mc.astype(F64)[:, None]).astype(F32)          # fma, single rounding
        p = np.exp2(x.astype(F64)).astype(F32)                                          # ex2 (exact here)
        for k in range(16):
            ls = p[:, k].copy() if (first and k == 0) else (ls + p[:, k]).astype(F32)
        pb = bf16_round(p)
        return ls, pb

    def route(self, alpha):
        a0, a1 = alpha[8 * TT], alpha[8 * TT + 4]
        if self.bug == "alpha_swap":
            a0, a1 = a1, a0
        return a0, a1

    def rescale(self, nb, a0, a1):
        if self.bug == "no_rescale":
            return
        mult = np.stack([a0, a1, a0, a1], axis=1).astype(F32)
        for mt in range(4):
            self.acc[mt][nb] = (self.acc[mt][nb] * mult).astype(F32)

    def pv(self, slot, pbs):
        V = self.V
        for kb in range(4):
            for mt in range(4):
                key, dcol = kernel_lane_addr(kb, mt)
                a = ldmatrix_x4_trans_model(V[slot], key, dcol)
                for nb in range(self.NB):
                    b0 = pbs[nb][:, 4 * kb + 0: 4 * kb + 2]
                    b1 = pbs[nb][:, 4 * kb + 2: 4 * kb + 4]
                    self.acc[mt][nb] = mma_model(self.acc[mt][nb], a, b0, b1)

    def update_one(self, s, slot, V):
        pbs, a0s, a1s = [], [], []
        for nb in range(self.NB):
            tm = self.quad_max(s[nb].max(axis=1))
            mn = np.maximum(self.m[nb], tm)
            if self.bug == "stale_max":
                mn = self.m[nb] if np.all(np.isfinite(self.m[nb])) else mn
            alpha = np.exp2(((self.m[nb] - mn).astype(F32) * C32).astype(F64)).astype(F32)
            ls, pb = self.probs(s[nb], (mn * C32).astype(F32), np.zeros(32, F32), True)
            self.l[nb] = (self.l[nb] * alpha + ls).astype(F32)
            self.m[nb] = mn
            a0, a1 = self.route(alpha)
            pbs.append(pb); a0s.append(a0); a1s.append(a1)
        for nb in range(self.NB):
            self.rescale(nb, a0s[nb], a1s[nb])
        self.pv(slot, pbs)

    def update_pair(self, s1, s2, V):
        pb1, pb2, a0s, a1s = [], [], [], []
        for nb in range(self.NB):
            tm = self.quad_max(np.maximum(s1[nb].max(axis=1), s2[nb].max(axis=1)))
            mn = np.maximum(self.m[nb], tm)
            alpha = np.exp2(((self.m[nb] - mn).astype(F32) * C32).astype(F64)).astype(F32)
            mc = (mn * C32).astype(F32)
            ls, p1 = self.probs(s1[nb], mc, np.zeros(32, F32), True)
            if self.bug == "pair_l_missing_p2":
                _, p2 = self.probs(s2[nb], mc, ls, False)
            else:
                ls, p2 = self.probs(s2[nb], mc, ls, False)
            self.l[nb] = (self.l[nb] * alpha + ls).astype(F32)
            self.m[nb] = mn
            a0, a1 = self.route(alpha)
            pb1.append(p1); pb2.append(p2); a0s.append(a0); a1s.append(a1)
        for nb in range(self.NB):
            self.rescale(nb, a0s[nb], a1s[nb])
        self.pv(0, pb1)
        if self.bug != "drop_tile2":
            self.pv(1, pb2)

    def run_launch(self, S, V, nt):
        self.V = V
        t = 0
        while t + 1 < nt:
            s1, s2 = self.load_scores(S[0]), self.load_scores(S[1])
            if self.G == 1:
                self.update_one(s1, 0, V)
                self.update_one(s2, 1, V)
            else:
                self.update_pair(s1, s2, V)
            t += 2
        if t < nt:
            self.update_one(self.load_scores(S[0]), 0, V)

    def finalize(self):
        out = np.zeros((8 * self.NB, D), F32)
        for nb in range(self.NB):
            lf = self.l[nb].copy()
            if self.bug != "l_no_quad":
                lf = (lf + lf[LANE ^ 1]).astype(F32)
                lf = (lf + lf[LANE ^ 2]).astype(F32)
            l0, l1 = lf[8 * TT], lf[8 * TT + 4]
            for mt in range(4):
                for i in range(4):
                    den = l1 if (i & 1) else l0
                    val = bf16_round((self.acc[mt][nb][:, i].astype(F64) / den.astype(F64)).astype(F32))   # RN division (fp64->fp32 double-rounding-free here)
                    q = nb * 8 + 2 * TT + (i & 1)
                    d = mt * 16 + GG + (8 if (i >> 1) else 0)
                    out[q, d] = val
        return out


def cfg(NB):
    QG = 8 if NB == 1 else 64
    return QG, QG // (8 * NB)


def model_run(NB, G, launches, bug=None):
    """all GW warps of one group; returns (QG,64) outputs."""
    QG, GW = cfg(NB)
    out = np.zeros((QG, D), F32)
    for wg in range(GW):
        w = WarpModel(NB, G, wg, bug)
        for S, V, nt in launches:
            w.run_launch(S, V, nt)
        out[wg * 8 * NB:(wg + 1) * 8 * NB] = w.finalize()
    return out


# ------------------------------------------------------------------------------------------------ selftest
def selftest():
    np.seterr(all="ignore")
    log = []
    ok = True
    # 0. bf16 rounding model
    xs = np.array([1.0, 1.00390625, 1.00390625 + 2 ** -9, 3.14159265, -2.5e-3, 65504.0, 1e-30, 0.0], F32)
    ref_b = np.array([float(np.float32(x)) for x in xs])
    assert np.all(bf16_round(xs) == bf16_round(bf16_round(xs)))
    assert abs(float(bf16_round(F32(1.00390625 + 2 ** -9))) - 1.0078125) < 1e-9          # tie to even (mantissa lsb)
    log.append("bf16 model: idempotent, ties-to-even ok")
    # 1. identity
    rng = np.random.default_rng(1)
    worst = 0.0
    for scn in SCENARIOS:
        for ch in ("A", "B"):
            la = make_case(scn, 8, ch, 100)
            S, V = tile_sequence(la)
            ref, cond, K = ref_fp64(la)
            for gr in (1, 2):
                for q in (0, 3, 7):
                    u = online_fp64(S[q], V, gr)
                    e = np.max(np.abs(u - ref[q]) / np.maximum(cond[q], 1e-300))
                    worst = max(worst, e)
    assert worst < 1e-12, worst
    log.append(f"identity: FP64 online softmax, grouping 1 and 2, == exact softmax; worst err/cond {worst:.2e} (< 1e-12)")
    # 2. layouts
    layout_selftest()
    log.append("layouts: ldmatrix.x4.trans addressing -> A=V^T fragments, mma m16n8k16 model == dense matmul, shuffle routing ok")
    # 3. model vs bound
    rows = []
    ndiff = ntot = 0
    maxdiff = 0.0
    for NB in (1, 2, 4, 8):
        QG, _ = cfg(NB)
        for scn in SCENARIOS:
            for ch in ("A", "B"):
                la = make_case(scn, QG, ch, 2000 + NB)
                outs = {}
                for G in (1, 2):
                    outs[G] = model_run(NB, G, la)
                    good, ratio, det = check_against_ref(outs[G], la, f"NB{NB} G{G} {scn}/{ch}")
                    rows.append((NB, G, scn, ch, ratio))
                    if not good:
                        ok = False
                        log.append("FAIL " + det)
                # arm-to-arm agreement: each within tau of ref, so within 2*tau*cond of each other
                ref, cond, K = ref_fp64(la)
                diff = np.abs(outs[1].astype(F64) - outs[2].astype(F64))
                ndiff += int((diff > 0).sum())
                ntot += diff.size
                maxdiff = max(maxdiff, float(np.max(diff / np.where(cond == 0, 1.0, cond))))
                if np.any(diff > 2 * tau_for(la) * cond) or np.any((cond == 0) & (diff != 0)):
                    ok = False
                    log.append(f"FAIL arm disagreement NB{NB} {scn}/{ch}")
    mx = max(r[4] for r in rows)
    log.append(f"model vs FP64 reference: {len(rows)} cases (4 NB x 2 arms x {len(SCENARIOS)} scenarios x 2 chains), max err/(tau*cond) = {mx:.3f} (<= 1 required)")
    # midpoint adversary: breaks the v1 bound (the reviewed counterexample), satisfied by the v2 bound
    la = make_case("midpoint", 8, "A", 1)
    mo = model_run(1, 2, la)
    refm, condm, Km = ref_fp64(la)
    e_mid = float(np.max(np.abs(mo.astype(F64) - refm) / condm))
    assert e_mid > tau_v1(Km), (e_mid, tau_v1(Km))
    assert e_mid < tau_for(la), (e_mid, tau_for(la))
    log.append(f"midpoint adversary (K={Km}): err/cond {e_mid:.5f} > v1 tau {tau_v1(Km):.5f} (v1 bound refuted) and < v2 tau {tau_for(la):.5f}; "
               f"2u+u^2 = {2 * U_BF16 + U_BF16 ** 2:.5f}")
    for NBm in (1, 2):
        for Gm in (1, 2):
            la2 = make_case("midpoint", 8 if NBm == 1 else 64, "B", 5)
            assert check_against_ref(model_run(NBm, Gm, la2), la2)[0]
    log.append(f"model G1-vs-G2 outputs (summation order / P-rounding scale differ by design): {ndiff}/{ntot} BF16 elements differ "
               f"({100.0 * ndiff / ntot:.2f}%), max |G1-G2|/cond = {maxdiff:.2e} (bound 2*tau ~ {2 * tau(1024, 3.0):.2e})")
    per = {}
    for NB, G, scn, ch, r in rows:
        per[(G, scn)] = max(per.get((G, scn), 0), r)
    log.append("  max err/(tau*cond) per arm/scenario: " + ", ".join(f"G{g}:{s}={v:.2f}" for (g, s), v in sorted(per.items())))
    # 4. teeth
    bugs = ["drop_tile2", "alpha_swap", "no_rescale", "l_no_quad", "stale_max", "pair_l_missing_p2"]
    for bug in bugs:
        caught = False
        for scn in SCENARIOS:
            la = make_case(scn, 8, "A", 3000)
            for G in ((2,) if bug in ("drop_tile2", "pair_l_missing_p2") else (1, 2)):
                good, ratio, _ = check_against_ref(model_run(1, G, la, bug), la)
                caught |= not good
        if not caught:
            ok = False
            log.append(f"FAIL: injected bug {bug} NOT caught")
        else:
            log.append(f"teeth: injected bug {bug} caught")
    print("\n".join(log))
    print("XP2 REF SELFTEST " + ("PASS" if ok else "FAIL"))
    return ok


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        sys.exit(0 if selftest() else 3)
    print(__doc__)
