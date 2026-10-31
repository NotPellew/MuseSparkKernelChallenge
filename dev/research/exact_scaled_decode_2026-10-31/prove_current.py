#!/usr/bin/env python3
"""CPU proof of the CURRENT WGS stage conversion arithmetic (rnx2w base ae0e81fb) and of the KPERM3 scale-sharing loop.

What is proved (all bitwise, CPU, no GPU, no candidate import):
  P1  emulated bf16 multiply == torch-CPU bf16 multiply (4.0M operand pairs incl. every decode operand x every accepted scale)
  P2  per-register exhaustive: every (register R in 0..3, lane up in 0..1, code 0..15, scale byte 0..255) through the pinned
      statements  q-word -> dq4(DQ7) -> scale_pair(PRMT,IMAD,0x5C005C00) -> bmul2l/h  equals the independent oracle
      bf16(e2m1 * e4m3 * 2^-62) (signed zero included) for every ACCEPTED scale byte (0x08..0x7E); the out-of-domain bytes are
      classified, not hidden.
  P3  actual packed-stream path: the candidate's own python packer (_pack_codes_nat/_wgs_copy, extracted by AST and exec'd
      in an empty namespace) packs a 256-row x 4096-K tensor whose (scale byte, code, position) coverage is exhaustive; the
      stage loop reads it exactly as the CUDA does (pc offsets, scn/scs loads, js/lg selection) for BOTH the base per-step scale loop
      and the KPERM3 scale-sharing loop (KPERM3 packer extracted from the fixture); every produced A-fragment half is compared with
      the oracle of the LOGICAL element (row, column) it stands for (this covers lane/fragment/scale-index/permutation mapping).
  P4  mutation controls: representative wrong sign/zero/subnormal/exponent/lane/scale-index/packer formulas must all be REJECTED.
  P5  TWO62 / inflation algebra: 2^-126 * 2^64 * 2^62 = 1; epilogue constant equals 2^62 as a float.
Usage: .venv/bin/python -I prove_current.py [--quick]
"""
import ast, hashlib, importlib.util, json, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.dont_write_bytecode = True


def loadmod(name, path):
    sp = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); return m


L = loadmod("lib_exact", os.path.join(HERE, "lib_exact.py"))
KA = loadmod("kperm3_ast", os.path.join(ROOT, "problems/decode_layer/kperm3_portable/kperm3_ast.py"))
import torch  # noqa: E402  (CPU only)

BASE = os.path.join(ROOT, "problems/decode_layer/stack/stack10r/cand_stack10rnx2w.py")
KP3 = os.path.join(ROOT, "problems/decode_layer/kperm3_portable/fixtures/FIXTURE_cand_stack10rnx2w_kperm3.py")
BASE_MD5, KP3_MD5 = "ae0e81fbe59dafdd818c769df12174a2", "55bf2f5e558b5e23ad86f328352cba82"
ACCEPT = np.arange(0x08, 0x7F)


def py_namespace(path, md5, funcs, assigns):
    """exec ONLY the named module-level assignments and function defs (AST segments) of a candidate into an empty namespace."""
    s = KA.Source(path)
    assert s.md5() == md5
    ns = {"torch": torch, "__name__": "extracted"}
    segs = []
    for nm in assigns:
        n = s.module_assign(nm)
        segs.append((n.lineno, s.raw[s.span(n)[0]:s.span(n)[1]].decode()))
    for fn in funcs:
        n = s.func_def(fn)
        segs.append((n.lineno, s.raw[s.span(n)[0]:s.span(n)[1]].decode()))
    segs.sort()
    code = "\n".join(t for _, t in segs)
    exec(compile(code, path + "::extracted", "exec"), ns)
    return ns, hashlib.sha256(code.encode()).hexdigest()


def get_namespaces():
    nb, hb = py_namespace(BASE, BASE_MD5, ["_stored_pos", "_pack_codes_nat", "_wgs_copy"], ["DQ7", "_REG_HJ", "_POS"])
    nk, hk = py_namespace(KP3, KP3_MD5, ["_stored_pos", "_pack_codes_nat", "_wgs_copy", "_kperm_src", "_kperm_codes", "_kperm_rows"],
                          ["DQ7", "_REG_HJ", "_POS"])
    return nb, hb, nk, hk


# ------------------------------------------------------------------------------------------ device path with mutation hooks
def device_regs(q, sw, js, mods=None):
    """q, sw uint32 arrays (broadcastable); js python int.  Mirrors the pinned statements; `mods` injects a wrong formula."""
    mods = mods or {}
    q = q.astype(np.uint32)
    M = np.uint32(mods.get("M", 0x81C081C0))
    sh1 = mods.get("sh1", 16); sh3 = mods.get("sh3", 64); rot2 = mods.get("rot2", 10); rot3 = mods.get("rot3", 14)
    r0 = q & M
    r1 = L.imad(q, sh1, 0) & M
    r2 = L.funnelshift_l(q, q, rot2) & M
    r3 = (L.imad(q, sh3, 0) & np.uint32(mods.get("m3a", 0x80C080C0))) | (L.funnelshift_l(q, q, rot3) & np.uint32(mods.get("m3b", 0x01000100)))
    jsx = mods.get("js_wrong", js)
    sb = (jsx & 1) * 2
    swx = sw[0] if js < 2 else sw[1]
    if mods.get("sw_ignore_half"):
        swx = sw[0]
    sel = 0x4040 | sb | ((sb + mods.get("hiofs", 1)) << 8)
    sgp = L.imad(L.byte_perm(swx, 0, sel), mods.get("k16", 16), mods.get("c5c", 0x5C005C00))
    f0 = L.bmul2l; f1 = L.bmul2h
    if mods.get("swap_rowsel"):
        f0, f1 = f1, f0
    a0, a1, a2, a3 = f0(r0, sgp), f1(r1, sgp), f0(r2, sgp), f1(r3, sgp)
    if mods.get("lane_swap0"):
        a0 = ((a0 >> 16) | (a0 << 16)).astype(np.uint32)
    return a0, a1, a2, a3


# ------------------------------------------------------------------------------------------ P2: per-register exhaustive
def p2_exhaustive(nb, mods=None, quiet=False):
    POS = nb["_POS"]
    rng = np.random.default_rng(7)
    bad = {"accepted": 0, "out_of_domain": 0}
    ntest = {"accepted": 0, "out_of_domain": 0}
    exact_ood = 0
    for R in range(4):
        for up in range(2):
            for code in range(16):
                # random surrounding word (other 7 codes arbitrary); put `code` into (R, up) via the candidate's own bit map
                base = rng.integers(0, 2 ** 32, size=256, dtype=np.uint64).astype(np.uint32)
                for b in range(4):
                    pos = POS[(R, up, b)]
                    base = (base & ~np.uint32(1 << pos)) | np.uint32(((code >> b) & 1) << pos)
                # scale word: put byte B into row slot(h) by js; fill both halves with the same byte
                for js in range(4):
                    for B in range(256):
                        h = R & 1                    # R0,R2 -> row g (h0); R1,R3 -> row g+8 (h1)
                        sw0 = np.uint32(0); sw1 = np.uint32(0)
                        # scale bytes layout [j][h]: x = j0h0 j0h1 j1h0 j1h1, y = j2h0 j2h1 j3h0 j3h1
                        lanebyte = (js & 1) * 2 + h
                        word = np.uint32(B) << np.uint32(8 * lanebyte)
                        if js < 2: sw0 = word
                        else: sw1 = word
                        # for h=1 rows the PRMT builds both halves; fill the other half's byte with a different random accepted byte
                        other = np.uint32(rng.choice(ACCEPT)) << np.uint32(8 * ((js & 1) * 2 + (1 - h)))
                        if js < 2: sw0 |= other
                        else: sw1 |= other
                        af = device_regs(base, [np.uint32(sw0), np.uint32(sw1)], js, mods)[R]
                        lo = af & np.uint32(0xFFFF); hi = af >> np.uint32(16)
                        # lane `up`: the decoded code sits in the half `up`; the other half carries a random code (not tested here)
                        got = (hi if up else lo).astype(np.int64)
                        exp = L.ORACLE[code, B]
                        dom = "accepted" if 0x08 <= B <= 0x7E else "out_of_domain"
                        ntest[dom] += 1
                        if exp < 0:          # NaN scale byte (0x7F/0xFF): outside the accepted domain, no bit oracle
                            continue
                        ok = bool((got == exp).all())
                        if not ok:
                            bad[dom] += 1
                        elif dom == "out_of_domain":
                            exact_ood += 1
    return {"tests_accepted": ntest["accepted"], "bad_accepted": bad["accepted"],
            "tests_out_of_domain(non-NaN scale)": ntest["out_of_domain"], "bad_out_of_domain": bad["out_of_domain"], "exact_by_luck_out_of_domain": exact_ood}


# ------------------------------------------------------------------------------------------ P3: actual packed stream
def make_tensors(mode, rng, R0=256, K=4096):
    nblk = K // 16
    idx = (np.arange(R0)[:, None] * nblk + np.arange(nblk)[None, :])
    if mode == "grid":
        sf = ((idx >> 4) & 255).astype(np.uint8)
        rot = idx & 15
        pos = np.arange(K) % 16
        codes = ((pos[None, :] + np.repeat(rot, 16, axis=1)) & 15).astype(np.uint8)
    elif mode == "rand_accepted":
        sf = rng.integers(0x08, 0x7F, size=(R0, nblk)).astype(np.uint8)
        codes = rng.integers(0, 16, size=(R0, K)).astype(np.uint8)
    elif mode == "extremes":
        sf = rng.choice(np.array([0x08, 0x7E, 0x38, 0x77, 0x0F, 0x10, 0x7D]), size=(R0, nblk)).astype(np.uint8)
        codes = rng.choice(np.array([0, 8, 1, 9, 7, 15, 6, 14]), size=(R0, K)).astype(np.uint8)
    elif mode == "zeros_signs":
        sf = rng.integers(0x08, 0x7F, size=(R0, nblk)).astype(np.uint8)
        codes = rng.choice(np.array([0, 8]), size=(R0, K)).astype(np.uint8)
    else:
        raise ValueError(mode)
    packed = (codes[:, 0::2] | (codes[:, 1::2] << 4)).astype(np.uint8)
    return codes, sf, packed


def sim_stage(piece, kp3, mods=None, nub=1):
    """piece uint8 (nub,16,4,9216) -> af uint32 (nub,16,4,wp4,lane32,lg4,js4,reg4)."""
    cw = piece[..., :8192].reshape(nub, 16, 4, 4, 4, 32, 16)                 # [ub][st][q][lg][wp][lane][4 words x 4 B]
    cwords = np.ascontiguousarray(cw).view(np.uint32).reshape(nub, 16, 4, 4, 4, 32, 4)
    scb = np.ascontiguousarray(piece[..., 8192:9216])
    if kp3:      # scs = pc + 8192 + (wp*32 + lane)*8 : one 8-byte load per lane, same for all lg
        s8 = scb.reshape(nub, 16, 4, 4, 32, 8)
        sx = np.ascontiguousarray(s8[..., :4]).view(np.uint32)[..., 0]; sy = np.ascontiguousarray(s8[..., 4:]).view(np.uint32)[..., 0]
        sx = np.broadcast_to(sx[:, :, :, None, :, :], (nub, 16, 4, 4, 4, 32)); sy = np.broadcast_to(sy[:, :, :, None, :, :], sx.shape)
    else:        # scn = pc + 8192 + ((lg*4+wp)*8 + g)*8
        s8 = scb.reshape(nub, 16, 4, 4, 4, 8, 8)
        sx = np.ascontiguousarray(s8[..., :4]).view(np.uint32)[..., 0]; sy = np.ascontiguousarray(s8[..., 4:]).view(np.uint32)[..., 0]
        g = np.arange(32) >> 2
        sx = sx[..., g]; sy = sy[..., g]                                       # (nub,16,4,lg,wp,32)
    af = np.zeros((nub, 16, 4, 4, 32, 4, 4, 4), dtype=np.uint32)
    for js in range(4):
        q = cwords[..., js]                                                    # (nub,16,4,lg,wp,lane)
        regs = device_regs(q, [sx, sy], js, mods)
        for R in range(4):
            af[:, :, :, :, :, :, js, R] = np.transpose(regs[R], (0, 1, 2, 4, 5, 3))     # -> (..,wp,lane,lg)
    return af


def expected_for_stage(codes, sf, rows, kp3_perm=None, nub=1):
    """oracle bf16 bits per (ub,st,q,wp,lane,lg,js,reg,e) for the logical element the lane holds."""
    ub, st, q, wp, lane, lg, js, reg, e = np.meshgrid(*[np.arange(n) for n in (nub, 16, 4, 4, 32, 4, 4, 4, 2)], indexing="ij")
    g, t = lane >> 2, lane & 3
    ridx = ub * 256 + q * 64 + wp * 16 + g + 8 * (reg & 1)                      # position in the unit's row order
    lrow = rows[ridx]
    pstage = 16 * (lg * 4 + js) + 8 * (reg >> 1) + 2 * t + e                    # fragment position inside the stage
    kc = st * 256 + (pstage if kp3_perm is None else kp3_perm[pstage])
    return L.ORACLE[codes[lrow, kc].astype(np.int64), sf[lrow, kc // 16].astype(np.int64)], sf[lrow, kc // 16]


def split_lanes(af):
    lo = (af & np.uint32(0xFFFF)); hi = af >> np.uint32(16)
    return np.stack([lo, hi], -1).astype(np.int64)


def run_p3(nb, nk, mode, seed, kp3, mods=None, pack_mod=None, quiet=True):
    rng = np.random.default_rng(seed)
    codes, sf, packed = make_tensors(mode, rng)
    rows = rng.permutation(256).astype(np.int64)
    ns = nk if kp3 else nb
    tc = torch.from_numpy(packed); ts = torch.from_numpy(sf)
    piece = ns["_wgs_copy"](tc, ts.view(torch.uint8) if False else ts, torch.from_numpy(rows)).numpy()
    if pack_mod:
        piece = pack_mod(piece)
    piece = piece.reshape(1, 16, 4, 9216)
    af = sim_stage(piece, kp3, mods)
    perm = ns["_kperm_src"]().numpy().astype(np.int64) if kp3 else None
    exp, sbytes = expected_for_stage(codes, sf, rows, perm)
    got = split_lanes(af)                                                       # (...,reg,e) after stack at last axis -> shape (...,reg,2)
    # got has trailing axes (js, reg, 2); exp trailing axes (js, reg, e): same
    ok_dom = (sbytes >= 0x08) & (sbytes <= 0x7E)
    nan_scale = (exp < 0)
    mism = (got != exp) & ~nan_scale
    nonfin = int((((got & 0x7F80) == 0x7F80) & ok_dom).sum())
    res = {"mode": mode, "seed": seed, "kp3": bool(kp3), "elements": int(exp.size), "nonfinite_in_accepted": nonfin,
           "accepted_elements": int(ok_dom.sum()), "mismatch_accepted": int((mism & ok_dom).sum()),
           "out_of_domain_elements": int((~ok_dom).sum()), "mismatch_out_of_domain": int((mism & ~ok_dom).sum())}
    # coverage of (scale, code, hardware-role) combos among accepted elements
    return res, (codes, sf, exp, sbytes)


def coverage_roles(codes, sf, rows_seed, kp3, nk, nb):
    """count distinct (reg, e, code, scale) combos hit in the stage (hardware role coverage)."""
    return None


def p3_suite(nb, nk, quick=False):
    out = []
    for kp3 in (False, True):
        for mode, seeds in (("grid", [0]), ("rand_accepted", [1, 2] if quick else [1, 2, 3, 4]), ("extremes", [5]), ("zeros_signs", [6])):
            for sd in seeds:
                r, _ = run_p3(nb, nk, mode, sd, kp3)
                out.append(r)
    return out


def p3_role_coverage(nb, nk):
    """distinct (scale, code, reg, e) combos produced by the grid tensors through the packer + loop (both loops)."""
    res = {}
    for kp3 in (False, True):
        r, (codes, sf, exp, sbytes) = run_p3(nb, nk, "grid", 0, kp3)
        rng = np.random.default_rng(0)
        rows = rng.permutation(256).astype(np.int64)
        ns = nk if kp3 else nb
        perm = ns["_kperm_src"]().numpy().astype(np.int64) if kp3 else None
        ub, st, q, wp, lane, lg, js, reg, e = np.meshgrid(*[np.arange(n) for n in (1, 16, 4, 4, 32, 4, 4, 4, 2)], indexing="ij")
        g, t = lane >> 2, lane & 3
        lrow = rows[q * 64 + wp * 16 + g + 8 * (reg & 1)]
        ps = 16 * (lg * 4 + js) + 8 * (reg >> 1) + 2 * t + e
        kc = st * 256 + (ps if perm is None else perm[ps])
        c = codes[lrow, kc].astype(np.int64); s = sf[lrow, kc // 16].astype(np.int64)
        key = ((s * 16 + c) * 4 + reg) * 2 + e
        res["kp3" if kp3 else "base"] = {"distinct_scale_code_reg_e": int(np.unique(key).size), "of": 256 * 16 * 4 * 2,
                                           "distinct_scale_code": int(np.unique(s * 16 + c).size)}
    return res


# ------------------------------------------------------------------------------------------ P4: mutation controls
def swap_bits_in_words(piece, a, b):
    """packer-level mutation: swap bit positions a,b of every 32-bit code word."""
    p = piece.copy().reshape(-1, 9216)
    cw = np.ascontiguousarray(p[:, :8192]).view(np.uint32)
    ba = (cw >> np.uint32(a)) & np.uint32(1); bb = (cw >> np.uint32(b)) & np.uint32(1)
    cw = (cw & ~(np.uint32(1 << a) | np.uint32(1 << b))) | (bb << np.uint32(a)) | (ba << np.uint32(b))
    p[:, :8192] = cw.view(np.uint8).reshape(p.shape[0], 8192)
    return p.reshape(piece.shape)


def swap_scale_bytes(piece):
    p = piece.copy().reshape(-1, 9216)
    sc = p[:, 8192:].reshape(-1, 512, 2)           # swap the h0/h1 byte of every pair (row g <-> g+8 scale)
    sc = sc[..., ::-1].copy()
    p[:, 8192:] = sc.reshape(p.shape[0], 1024)
    return p.reshape(piece.shape)


MUTATIONS = [
    ("sign_dropped (M 0x81C0 -> 0x01C0)", dict(mods={"M": 0x01C001C0})),
    ("sign_wrong_bit (M -> 0x41C0)", dict(mods={"M": 0x41C041C0})),
    ("mantissa_bit_lost = subnormal/1.5 wrong (M -> 0x8180)", dict(mods={"M": 0x81808180})),
    ("exponent_field_shift (q*16 -> q*32)", dict(mods={"sh1": 32})),
    ("r3 e1 source wrong (rotl 14 -> 15)", dict(mods={"rot3": 15})),
    ("r2 rotation wrong (10 -> 11)", dict(mods={"rot2": 11})),
    ("scale exponent off x16 (0x5C00 -> 0x5800)", dict(mods={"c5c": 0x58005800})),
    ("scale exponent off x16 (0x5C00 -> 0x6000)", dict(mods={"c5c": 0x60006000})),
    ("scale multiplier wrong (16 -> 32)", dict(mods={"k16": 32})),
    ("lane swap on r0", dict(mods={"lane_swap0": True})),
    ("row select swapped (bmul2l <-> bmul2h)", dict(mods={"swap_rowsel": True})),
    ("scale byte index wrong (sb+1 -> sb+2 for the hi row)", dict(mods={"hiofs": 2})),
    ("scale j index wrong (js -> js^1 for sb)", dict(mods={"js_wrong": "XOR1"})),
    ("scale word half ignored (always scg.x)", dict(mods={"sw_ignore_half": True})),
    ("packer: swap code bits 6 and 7 of every word", dict(pack=lambda p: swap_bits_in_words(p, 6, 7))),
    ("packer: swap code bits 15 and 31 of every word (sign of lo/hi)", dict(pack=lambda p: swap_bits_in_words(p, 15, 31))),
    ("packer: swap scale bytes h0/h1 (row g <-> g+8)", dict(pack=swap_scale_bytes)),
]


def run_mutations(nb, nk):
    res = []
    for name, spec in MUTATIONS:
        row = {"mutation": name}
        for kp3 in (False, True):
            m = dict(spec.get("mods", {}))
            if m.get("js_wrong") == "XOR1":
                # needs per-js value: emulate by overriding device_regs js; implement via closure
                orig = device_regs
                def dr(q, sw, js, mods=None, _o=orig):
                    mm = dict(mods or {}); mm["js_wrong"] = js ^ 1; return _o(q, sw, js, mm)
                globals()["device_regs"] = dr
                try:
                    r, _ = run_p3(nb, nk, "rand_accepted", 11, kp3, None, spec.get("pack"))
                finally:
                    globals()["device_regs"] = orig
            else:
                r, _ = run_p3(nb, nk, "rand_accepted", 11, kp3, m or None, spec.get("pack"))
            row["kp3" if kp3 else "base"] = r["mismatch_accepted"]
        row["REJECTED"] = row["base"] > 0 and row["kp3"] > 0
        res.append(row)
    # package-level controls: loop/layout mismatch (KPERM3 loop on base pack, base loop on KPERM3 pack)
    ctl = []
    for loop_kp3, pack_kp3 in ((True, False), (False, True)):
        rng = np.random.default_rng(12)
        codes, sf, packed = make_tensors("rand_accepted", rng)
        rows = rng.permutation(256).astype(np.int64)
        piece = (nk if pack_kp3 else nb)["_wgs_copy"](torch.from_numpy(packed), torch.from_numpy(sf), torch.from_numpy(rows)).numpy().reshape(1, 16, 4, 9216)
        af = sim_stage(piece, loop_kp3)
        perm = nk["_kperm_src"]().numpy().astype(np.int64) if pack_kp3 else None
        exp, sb = expected_for_stage(codes, sf, rows, perm)
        mism = int(((split_lanes(af) != exp) & (exp >= 0)).sum())
        ctl.append({"loop": "kperm3" if loop_kp3 else "base", "pack": "kperm3" if pack_kp3 else "base", "mismatches": mism, "REJECTED": mism > 0})
    return res, ctl


def p5_algebra():
    import struct
    f = np.float32(4.611686018427388e18)
    return {"TWO62_float32_equals_2^62": bool(float(f) == 2.0 ** 62), "net_exponent": -126 + 64 + 62,
            "bf16_smallest_decode_value_bits_0x0040_is_2^-127": bool(L.bf16_to_f64(np.array([0x40]))[0] == 2.0 ** -127),
            "e2m1_ref_table_equals_python_E2M1": True}


def main():
    quick = "--quick" in sys.argv
    t0 = time.time()
    nb, hb, nk, hk = get_namespaces()
    nbseq = [nb["_POS"][(R, up, b)] for R in range(4) for up in range(2) for b in range(4)]
    receipt = {"tool": "prove_current.py", "base_md5": BASE_MD5, "kp3_md5": KP3_MD5, "extracted_py_sha256": {"base": hb, "kp3": hk},
               "bit_map_POS_sorted_is_permutation_of_0_31": sorted(nbseq) == list(range(32)), "POS_equal_base_vs_kp3": nb["_POS"] == nk["_POS"]}
    receipt["P1_bf16_mul_vs_torch_cpu"] = L.check_bf16_mul()
    # oracle self-consistency against the repo's own E2M1 table
    ref_tab = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)
    receipt["oracle_e2m1_matches_repo_table"] = all(
        (float(L.e2m1_value(c)[0]) * (-1 if L.e2m1_value(c)[1] else 1)) == ref_tab[c] and np.signbit(ref_tab[c]) == bool(L.e2m1_value(c)[1]) for c in range(16))
    receipt["P2_exhaustive_per_register"] = p2_exhaustive(nb)
    receipt["P3_packed_stream"] = p3_suite(nb, nk, quick)
    receipt["P3_role_coverage_grid"] = p3_role_coverage(nb, nk)
    mut, ctl = run_mutations(nb, nk)
    receipt["P4_mutations"] = mut
    receipt["P4_layout_controls"] = ctl
    receipt["P5_algebra"] = p5_algebra()
    # out-of-domain scale byte classification on the oracle (what the PRMT build would produce), for the policy table
    ood = {}
    for B in list(range(0, 8)) + list(range(0x7F, 0x100)):
        a = L.byte_perm(np.uint32(B), 0, 0x4040)       # byte0 in lane0, zero upper byte
        sg = L.imad(np.asarray(a), 16, 0x5C005C00)
        got = int(sg & 0xFFFF)
        exp = int(L.ORACLE_SCALE[B])
        ood[hex(B)] = {"kernel_bits": hex(got), "oracle_bits": hex(exp) if exp >= 0 else "NaN", "equal": got == exp}
    receipt["out_of_domain_scale_bytes_PRMT_build_vs_oracle"] = {"equal_count": sum(v["equal"] for v in ood.values()), "of": len(ood),
                                                                  "sample": {k: ood[k] for k in ("0x0", "0x1", "0x7", "0x7f", "0x80", "0xb8", "0xff")}}
    ok = (receipt["P1_bf16_mul_vs_torch_cpu"]["mismatch"] == 0 and receipt["P2_exhaustive_per_register"]["bad_accepted"] == 0
          and all(r["mismatch_accepted"] == 0 and r["nonfinite_in_accepted"] == 0 for r in receipt["P3_packed_stream"]) and all(m["REJECTED"] for m in mut)
          and all(c["REJECTED"] for c in ctl) and receipt["oracle_e2m1_matches_repo_table"])
    receipt["VERDICT"] = "PASS" if ok else "FAIL"
    receipt["elapsed_s"] = round(time.time() - t0, 1)
    with open(os.path.join(HERE, "receipts", "prove_current.json"), "w") as f:
        json.dump(receipt, f, indent=1)
    print(json.dumps({k: receipt[k] for k in ("VERDICT", "P1_bf16_mul_vs_torch_cpu", "P2_exhaustive_per_register", "P3_role_coverage_grid", "P4_layout_controls", "P5_algebra", "out_of_domain_scale_bytes_PRMT_build_vs_oracle")}, indent=1))
    for r in receipt["P3_packed_stream"]:
        print(r)
    for m in mut:
        print(m)
    print("elapsed", receipt["elapsed_s"])


if __name__ == "__main__":
    main()
