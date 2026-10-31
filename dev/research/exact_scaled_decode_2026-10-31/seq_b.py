#!/usr/bin/env python3
"""Sequence B: scale-amortized direct reconstruction with a per-scale PRMT register table (bases s and 1.5 s, powers of two).
CPU proof that it reproduces EXACTLY the same A-fragment bf16 bits as the current dq4 + HMUL2 path, plus mutation controls.

  per scale pair (per lane, per k16 step j; shared by the 4 load groups under KPERM3):
     sgq   = PRMT(scale bytes) * 16 + 0x1D001D00            # bf16x2(e4m3 * 2^-62)  [= current sgp - 0x3F003F00, constant folded]
     s15   = HMUL2(sgq, bf16x2(1.5))                         # exact: <=5 significant bits
     e1..e7: e1=sgq-0x00800080  e2=sgq  e3=s15  e4=sgq+0x00800080  e5=s15+0x00800080  e6=sgq+0x01000100  e7=s15+0x01000100  (e0 = 0)
     byte-gather network (16 PRMT) -> for row g and row g+8: LOa, LOb, HIa, HIb (8-byte LO and HI tables indexed by magnitude index u)
  per code word (8 codes -> 4 bf16x2 registers; layout below):
     t = w & 0x77777777 ; selg = t ; selg8 = t >> 16
     lo4 = PRMT(LOa, LOb, sel) ; hi4 = PRMT(HIa, HIb, sel) ; R_even = PRMT(lo4, hi4, 0x5140) ; R_odd = PRMT(lo4, hi4, 0x7362)
     sign: R |= (w << (12-4R)) & 0x80008000
  stored word layout (prepare-time lossless re-encode of the 4-bit codes; same 32 bits per 8 codes): nibble i bits[2:0] = magnitude
  index u (0,.5,1,1.5,2,3,4,6) of selector slot i; nibble bit3 = sign of register R=i%4 (lo-lane code if i<4, hi-lane code if i>=4).
  slots: 0..3 = [R0lo,R0hi,R2lo,R2hi] (row g), 4..7 = [R1lo,R1hi,R3lo,R3hi] (row g+8).
"""
import importlib.util, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.dont_write_bytecode = True


def loadmod(name, path):
    sp = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); return m


L = loadmod("lib_exact", os.path.join(HERE, "lib_exact.py"))
P = loadmod("prove_current", os.path.join(HERE, "prove_current.py"))
U = np.uint32

BF16_1P5 = U(0x3FC03FC0)


def bmul2_pair(a, b):
    lo = L.bf16_mul(a & U(0xFFFF), b & U(0xFFFF)); hi = L.bf16_mul(a >> U(16), b >> U(16))
    return (lo | (hi << U(16))).astype(np.uint32)


def scale_q(sw, js, mods):
    sb = (js & 1) * 2
    sel = 0x4040 | sb | ((sb + 1) << 8)
    return L.imad(L.byte_perm(sw, 0, sel), 16, mods.get("c1d", 0x1D001D00))


def build_tables(sgq, mods):
    d = U(mods.get("dexp", 0x00800080)); d2 = U(mods.get("dexp2", 0x01000100))
    s15 = bmul2_pair(sgq, U(mods.get("onep5", 0x3FC03FC0)))
    z = np.zeros_like(sgq)
    e = [z, sgq - d, sgq, s15, sgq + d, s15 + d, sgq + d2, s15 + d2]
    if mods.get("zero_nonzero"): e[0] = sgq
    LB = [L.byte_perm(e[2 * i], e[2 * i + 1], 0x6240) for i in range(4)]
    HB = [L.byte_perm(e[2 * i], e[2 * i + 1], 0x7351) for i in range(4)]
    t = {}
    for name, B in (("LO", LB), ("HI", HB)):
        t[name + "g_a"] = L.byte_perm(B[0], B[1], 0x5410); t[name + "g8_a"] = L.byte_perm(B[0], B[1], 0x7632)
        t[name + "g_b"] = L.byte_perm(B[2], B[3], 0x5410); t[name + "g8_b"] = L.byte_perm(B[2], B[3], 0x7632)
    return t


def decode_B(w, sw, js, mods=None):
    mods = mods or {}
    sgq = scale_q(sw[0] if js < 2 else sw[1], js, mods)
    T = build_tables(sgq, mods)
    t = w & U(0x77777777)
    selg, selg8 = t, t >> U(16)
    if mods.get("swap_rows"): selg, selg8 = selg8, selg
    if mods.get("idx_off"): selg = (selg + U(0x1111)) & U(0x7777)
    lo_g = L.byte_perm(T["LOg_a"], T["LOg_b"], selg); hi_g = L.byte_perm(T["HIg_a"], T["HIg_b"], selg)
    lo_g8 = L.byte_perm(T["LOg8_a"], T["LOg8_b"], selg8); hi_g8 = L.byte_perm(T["HIg8_a"], T["HIg8_b"], selg8)
    m_even, m_odd = (0x5140, 0x7362) if not mods.get("merge_swap") else (0x1540, 0x3762)
    R0 = L.byte_perm(lo_g, hi_g, m_even); R2 = L.byte_perm(lo_g, hi_g, m_odd)
    R1 = L.byte_perm(lo_g8, hi_g8, m_even); R3 = L.byte_perm(lo_g8, hi_g8, m_odd)
    sm = U(mods.get("signmask", 0x80008000))
    sh = mods.get("signsh", (12, 8, 4, 0))
    R0 |= (w << U(sh[0])) & sm; R1 |= (w << U(sh[1])) & sm; R2 |= (w << U(sh[2])) & sm; R3 |= (w << U(sh[3])) & sm
    return R0, R1, R2, R3


def reencode_B(piece, POS):
    """base WGS piece (nub,16,4,9216) -> same piece with the code words re-encoded to the B layout (lossless per word).
    Uses the candidate's own bit map POS to read the 8 logical codes (R, up) of every word."""
    p = piece.copy().reshape(-1, 9216)
    cw = np.ascontiguousarray(p[:, :8192]).view(np.uint32).copy()
    code = {}
    for R in range(4):
        for up in range(2):
            c = np.zeros(cw.shape, dtype=np.uint32)
            for b in range(4):
                c |= ((cw >> U(POS[(R, up, b)])) & U(1)) << U(b)
            code[(R, up)] = c
    def split(c):
        mag = ((c >> 1) & 3).astype(np.uint32) * 2 + (c & 1)     # u = 2*e + m with e = 2 bits: e1 e0 m -> index 0..7  [(c>>1)&3 = e]
        return mag, (c >> 3) & U(1)
    # magnitude index: u = 4*e1 + 2*e0 + m = (c & 7)   (nibble s e1 e0 m)
    slots = [(0, 0), (0, 1), (2, 0), (2, 1), (1, 0), (1, 1), (3, 0), (3, 1)]       # selector slot i -> (R, up)
    w = np.zeros(cw.shape, dtype=np.uint32)
    for i, (R, up) in enumerate(slots):
        c = code[(R, up)]
        w |= (c & U(7)) << U(4 * i)
    for R in range(4):
        for up in range(2):
            c = code[(R, up)]
            w |= ((c >> U(3)) & U(1)) << U(4 * R + 3 + 16 * up)
    p[:, :8192] = w.view(np.uint8).reshape(p.shape[0], 8192)
    return p.reshape(piece.shape)


def sim_B(piece, kp3, mods=None, nub=1):
    cw = piece[..., :8192].reshape(nub, 16, 4, 4, 4, 32, 16)
    cwords = np.ascontiguousarray(cw).view(np.uint32).reshape(nub, 16, 4, 4, 4, 32, 4)
    scb = np.ascontiguousarray(piece[..., 8192:9216])
    assert kp3
    s8 = scb.reshape(nub, 16, 4, 4, 32, 8)
    sx = np.ascontiguousarray(s8[..., :4]).view(np.uint32)[..., 0]; sy = np.ascontiguousarray(s8[..., 4:]).view(np.uint32)[..., 0]
    sx = np.broadcast_to(sx[:, :, :, None, :, :], (nub, 16, 4, 4, 4, 32)); sy = np.broadcast_to(sy[:, :, :, None, :, :], sx.shape)
    af = np.zeros((nub, 16, 4, 4, 32, 4, 4, 4), dtype=np.uint32)
    for js in range(4):
        regs = decode_B(cwords[..., js], [sx, sy], js, mods)
        for R in range(4):
            af[:, :, :, :, :, :, js, R] = np.transpose(regs[R], (0, 1, 2, 4, 5, 3))
    return af


def run_B(nb, nk, mode, seed, mods=None, pack_post=None):
    rng = np.random.default_rng(seed)
    codes, sf, packed = P.make_tensors(mode, rng)
    rows = rng.permutation(256).astype(np.int64)
    piece = nk["_wgs_copy"](P.torch.from_numpy(packed), P.torch.from_numpy(sf), P.torch.from_numpy(rows)).numpy().reshape(1, 16, 4, 9216)
    pieceB = reencode_B(piece, nk["_POS"])
    if pack_post: pieceB = pack_post(pieceB)
    af = sim_B(pieceB, True, mods)
    perm = nk["_kperm_src"]().numpy().astype(np.int64)
    exp, sbytes = P.expected_for_stage(codes, sf, rows, perm)
    got = P.split_lanes(af)
    ok_dom = (sbytes >= 0x08) & (sbytes <= 0x7E)
    mism = (got != exp) & (exp >= 0)
    # ALSO bitwise against the CURRENT (KPERM3) path on the same logical data
    af_cur = P.sim_stage(piece, True)
    same_as_current = int((af_cur != af).sum())
    return {"mode": mode, "seed": seed, "elements": int(exp.size), "accepted": int(ok_dom.sum()),
            "mismatch_vs_oracle_accepted": int((mism & ok_dom).sum()), "A_fragment_words_differing_from_current_KPERM3_path_all_256_scale_bytes": same_as_current}


MUTS_B = [
    ("zero entry nonzero (e0 = sgq)", {"zero_nonzero": True}),
    ("exponent step wrong (0x80 -> 0x100)", {"dexp": 0x01000100}),
    ("1.5 factor wrong (1.5 -> 1.25)", {"onep5": 0x3FA03FA0}),
    ("scale constant wrong (0x1D00 -> 0x1C80)", {"c1d": 0x1C801C80}),
    ("row tables swapped (g <-> g+8)", {"swap_rows": True}),
    ("selector index off by one", {"idx_off": True}),
    ("lane merge selectors wrong (0x5140 -> 0x1540)", {"merge_swap": True}),
    ("sign mask dropped", {"signmask": 0}),
    ("sign shift wrong (R0: 12 -> 11)", {"signsh": (11, 8, 4, 0)}),
    ("sign shift wrong (R3: 0 -> 1)", {"signsh": (12, 8, 4, 1)}),
]


def main():
    nb, hb, nk, hk = P.get_namespaces()
    out = {"tool": "seq_b.py", "extracted_py_sha256": {"base": hb, "kp3": hk}}
    res = []
    for mode, seeds in (("grid", [0]), ("rand_accepted", [1, 2, 3]), ("extremes", [5]), ("zeros_signs", [6])):
        for sd in seeds:
            r = run_B(nb, nk, mode, sd)
            res.append(r); print(r)
    out["exactness"] = res
    mut = []
    for name, m in MUTS_B:
        r = run_B(nb, nk, "rand_accepted", 11, m)
        mut.append({"mutation": name, "mismatch_vs_oracle_accepted": r["mismatch_vs_oracle_accepted"], "REJECTED": r["mismatch_vs_oracle_accepted"] > 0})
        print(mut[-1])
    # packer-level: swap two sign slots in the stored word
    def swap_slots(p, a=3, b=7):
        return P.swap_bits_in_words(p, a, b)
    for name, f in (("stored layout: sign slots of R0/R1 swapped", lambda p: P.swap_bits_in_words(p, 3, 7)),
                    ("stored layout: idx bit0 of slots 0/1 swapped", lambda p: P.swap_bits_in_words(p, 0, 4))):
        r = run_B(nb, nk, "rand_accepted", 11, None, f)
        mut.append({"mutation": name, "mismatch_vs_oracle_accepted": r["mismatch_vs_oracle_accepted"], "REJECTED": r["mismatch_vs_oracle_accepted"] > 0})
        print(mut[-1])
    out["mutations"] = mut
    ok = all(r["mismatch_vs_oracle_accepted"] == 0 for r in res) and all(m["REJECTED"] for m in mut)
    out["VERDICT"] = "PASS" if ok else "FAIL"
    json.dump(out, open(os.path.join(HERE, "receipts", "seq_b.json"), "w"), indent=1)
    print("seq_b VERDICT", out["VERDICT"])


if __name__ == "__main__":
    main()
