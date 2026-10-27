"""PENDING YANNIC'S APPROVAL - NOT A SUBMIT CANDIDATE UNTIL APPROVED: cand_o8a_frozen.py + lossless 12-bit compressed
projections (the bf16 track's lskc, dev/cz7/cand_cz7_f3.py, with an added PDL mode 2) in the layer's timed path.

Takes the lskc CUDA source / packing / exception lists from a generated lab file (o8/_lab_cz2_o8c.py = make_lab_cz.py
+ patch_cz_pdl.py: variant list trimmed to the F3 table's 5 compressed variants, PDL mode 2 = griddepcontrol.wait at
kernel start + early trigger, coherent x loads) and wires them into _gemm as a plan choice
("lskc", (var, S, evict, minsmem, pdl mode), plain fallback choice). CZ_PLAN = O8-5's in-layer winner cz_all2
(check 55577518968a4439: T1 -2.8/-2.5, T8 -2.0/-2.4, T16 -2.6/-4.2 us s/f): pooler (+ unpooler at T16) compressed
without PDL like the plain plans, qkv compressed with PDL mode 2 like the plain plan. prepare() packs the three
weights (guard: non-finite / too many out-of-window weights / exception cap -> that weight stays plain), checks every
config on device (FP32 reference, exception-column probes bit-exact) at the bucket's smallest and largest token count
and every n the layer launches, substitutes the plans, then re-runs _warm_plans (plans vs SAFE_PLAN on the judge).
Weights: BF16 stays BF16 (planes = exact low byte + 4-bit sign/exponent code; exceptions = col << 16 | own BF16 bits;
the plain BF16 weights are kept for the other buckets).
usage: python make_cz9.py <o9 frozen.py> <o8/_lab_cz2_o8c.py> <out.py>  (o9 copy of o8/make_cz_cand.py + window guard)"""
import sys

base_path, lab_path, out_path = sys.argv[1:4]
base = open(base_path).read()
lab = open(lab_path).read()
# o9: the lab file's cz block is self-contained (lskc source, packing, exception lists); the base may be any o8a
# descendant with the same _gemm / plan helpers (the substitutions below assert their anchors)
i = lab.index("# ============================================================================ LAB o8-cz: lskc (dev/cz7/cand_cz7_f3.py)")
j = lab.index("# ============================================================================ LAB o8-cz (prepare only; information only)")
cz = lab[i:j]
cz = cz.replace("# ============================================================================ LAB o8-cz: lskc (dev/cz7/cand_cz7_f3.py)",
                "# ============================================================================ lskc: lossless 12-bit compressed BF16 projections (round o8z)")
cz = cz.replace("# the F3 table. Lab only: built and used by the prepare-time measurement below, never by kernel_fn.",
                "# the F3 table (CZ_TABLE, reference only; CZ_PLAN below is what the layer uses). PDL mode 2 added (o8/patch_cz_pdl.py).")
assert "lskc_launch" in cz and "def _cz_pack" in cz and "def _cz_exc" in cz and "int64_t pdl" in cz
# window-position guard (bf16 track review N1): the window's lowest exponent 2Q must keep Wa = 2^(2Q-127) inside
# [2^-110, 1]; otherwise that matrix stays plain BF16
_g_old = """    q = int(qs[int(cover.argmax())])
    inw = (e >= 2 * q) & (e < 2 * q + 16)
"""
_g_new = """    q = int(qs[int(cover.argmax())])
    if not -110 <= 2 * q - 127 <= 0:  # window-position guard: Wa = 2^(2Q-127) in [2^-110, 1], else plain BF16
        return None, f"window 2Q-127={2 * q - 127}"
    inw = (e >= 2 * q) & (e < 2 * q + 16)
"""
assert cz.count(_g_old) == 1
cz = cz.replace(_g_old, _g_new)


def sub(s, old, new, n=1):
    c = s.count(old)
    assert c == n, (c, old[:80])
    return s.replace(old, new)


out = base
out = sub(out, '''def _gemm(x, w, choice, state, pdl, pf=0, bnd=None, mom=None):
''', '''def _gemm(x, w, choice, state, pdl, pf=0, bnd=None, mom=None):
    if choice[0] == "lskc":  # lossless 12-bit compressed weight (round o8z), else its plain fallback choice
        if bnd is None and mom is None:
            out = _cz_gemm(x, w, choice, state, pdl)
            if out is not None:
                return out
        choice = choice[2]
''')
out = sub(out, '''    out = {k: (v[2] if isinstance(v, tuple) and len(v) == 3 and v[0] == "lsk" else v) for k, v in plan.items()}''',
          '''    def plain(v):
        while isinstance(v, tuple) and len(v) == 3 and v[0] in ("lsk", "lskc"):
            v = v[2]
        return v

    out = {k: plain(v) for k, v in plan.items()}''')
out = sub(out, '''    for key in ("qkv", "o", "pooler", "unpooler", "router"):
        c = out[key]
        if c[0] == "lsk":''', '''    for key in ("qkv", "o", "pooler", "unpooler", "router"):
        c = out[key]
        if c[0] in ("lsk", "lskc"):''')
out = sub(out, '''def _fmt_choice(c):
''', '''def _fmt_choice(c):
    if c[0] == "lskc":
        var, sp, ev, mins, upd = c[1]
        return f"C{var}:s{sp}{'e' if ev else ''}{f'p{upd}' if upd else ''}"
''')

tail = '''
CZ_ENABLE = True
CZ_CORES = True  # cz7's single-wave filter for cluster configs (performance only; off for local plumbing tests)
# per bucket: projection -> lskc config (var, S, evict, minsmem, PDL mode), O8-5's in-layer winner cz_all2
CZ_PLAN = {
    1: {"pooler": (132, 2, 1, 0, 0), "qkv": (132, 3, 0, 0, 2)},
    8: {"pooler": (102, 2, 1, 0, 0), "qkv": (132, 3, 0, 0, 2)},
    16: {"pooler": (138, 2, 1, 0, 0), "unpooler": (104, 1, 1, 0, 0), "qkv": (138, 4, 0, 0, 2)},
}
_CZ = {"mod": None, "err": None}
_CZ_W = {"qkv": "qkv_gate", "pooler": "pooler", "unpooler": "unpooler"}


def _cz_build():
    if _CZ["mod"] is None and _CZ["err"] is None:
        import tempfile
        from torch.utils.cpp_extension import load_inline
        t0 = time.time()
        try:
            cc = torch.cuda.get_device_capability()
            arch = f"{cc[0]}{cc[1]}" + ("a" if cc[0] >= 9 else "")
            tag = _ms_hashlib.md5((_CZ_SRC + _CZ_CPP).encode()).hexdigest()[:10]
            bdir = _ms_os.path.join(tempfile.gettempdir(), f"okc_cz_{arch}_{tag}")
            _ms_os.makedirs(bdir, exist_ok=True)
            _CZ["mod"] = load_inline(f"okc_cz_{arch}_{tag}", _CZ_CPP, cuda_sources=_CZ_SRC,
                                     functions=["lskc_launch", "lskc_occupancy"],
                                     extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}"],
                                     build_directory=bdir, verbose=False)
            print(f"[cz] built in {time.time() - t0:.1f}s (sm_{arch}, {len(CZ_LSKC_VARS)} variants)", flush=True)
        except Exception as e:  # noqa: BLE001
            _CZ["err"] = f"{type(e).__name__}: {str(e)[-300:]}"
            print(f"[cz] build failed: {_CZ['err']}", flush=True)
    return _CZ["mod"]


def _cz_shape_ok(lc, m, n, cfg):
    var, s, ev, mins = cfg[:4]
    if var not in CZ_LSKC_VARS:
        return False
    nb, rbw, d = CZ_LSKC_VARS[var]
    return (1 <= m <= LSK_MAX_ROWS * nb * 8 and n % (rbw * 16) == 0 and n <= lc["n"] and lc["k"] % 64 == 0
            and 1 <= s <= min(8, lc["k"] // 64) and lc["exc"].get((rbw * 16, s)) is not None)


def _cz_run(cfg, x, lc, n, pdl):
    var, s, ev, mins = cfg[:4]
    m, k = x.shape
    nb, rbw, d = CZ_LSKC_VARS[var]
    ent, off, cap = lc["exc"][(rbw * 16, s)]
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    err = _CZ["mod"].lskc_launch(var, lc["planes"].data_ptr(), x.data_ptr(), out.data_ptr(), m, n, k, s, ev, mins,
                                 ent.data_ptr(), off.data_ptr(), cap, lc["q4"], lc["neg_wa"], int(pdl),
                                 torch.cuda.current_stream().cuda_stream)
    if err:
        raise RuntimeError(f"lskc_launch {cfg} m={m} n={n}: cuda error {err}")
    return out


def _cz_gemm(x, w, choice, state, pdl):
    """lskc projection, or None when this call cannot take it (no module / packed weight / shape)."""
    cz = state.get("cz")
    if cz is None or not _lsk_x_ok(x):
        return None
    lc = cz.get(w.data_ptr())
    if lc is None or w.shape[1] != lc["k"] or not _cz_shape_ok(lc, x.shape[0], w.shape[0], choice[1]):
        return None
    return _cz_run(choice[1], x, lc, w.shape[0], choice[1][4] if pdl else 0)


def _cz_check(lc, w, m, n, cfg, gen):
    """'' if cfg computes x @ w[:n].T right here: random rows within 5e-3 of FP64 and finite, single-nonzero rows on
    exception columns bit-exact (the exact patch path)."""
    k = w.shape[1]
    dev = w.device
    x = (torch.randn((m, k), generator=gen, device=dev) * 0.5).to(torch.bfloat16)
    out = _cz_run(cfg, x, lc, n, 0)
    ref = x.double() @ w[:n].double().T
    err = float((out.double() - ref).norm() / ref.norm())
    if not err < 5e-3 or not bool(torch.isfinite(out).all()):
        return f"err {err:.1e}"
    rows, cols = lc["rows"], lc["cols"]
    sel = cols[rows < n]
    if sel.numel():
        pick = sel[torch.randperm(sel.numel(), generator=torch.Generator(device="cpu").manual_seed(m),
                                  device="cpu").to(dev)[:m]]
        xp = torch.zeros((m, k), device=dev, dtype=torch.bfloat16)
        rr = torch.arange(m, device=dev) % pick.numel()
        xp[torch.arange(m, device=dev), pick[rr]] = 8.0
        o2 = _cz_run(cfg, xp, lc, n, 0)
        want = (8.0 * w[:n, pick[rr]].float().T).to(torch.bfloat16)
        if not torch.equal(o2, want):
            return "exception probes not exact"
    torch.cuda.synchronize()
    return ""


def _cz_setup(state):
    """Pack the weights CZ_PLAN uses, check every (bucket, projection) config here, substitute the plans."""
    t0 = time.time()
    if _cz_build() is None:
        return
    lcs, msg = {}, []
    for proj in sorted({p for ent in CZ_PLAN.values() for p in ent}):
        w = state[_CZ_W[proj]]
        try:
            lc, why = _cz_pack(w)
        except Exception as e:  # noqa: BLE001
            lc, why = None, f"{type(e).__name__}: {str(e)[:80]}"
        if lc is None:
            msg.append(f"{proj}: plain ({why})")
            continue
        lcs[proj] = lc
        msg.append(f"{proj}: Q={lc['q']} exc {lc['nexc']} ({lc['nexc'] / (lc['n'] * lc['k']):.4%})")
    gen = torch.Generator(device=state["qkv_gate"].device).manual_seed(4242)
    mod = _CZ["mod"]
    state["cz"] = {}
    adopted = []
    for b, ent in sorted(CZ_PLAN.items()):
        plan = dict(state["plans"][b])
        lo = BUCKETS[BUCKETS.index(b) - 1] + 1 if BUCKETS.index(b) else 1
        for proj, cfg in sorted(ent.items()):
            lc = lcs.get(proj)
            if lc is None or plan[proj][0] not in ("lsk", "skinny", "skinnyR", "skinny_fused", "cublas", "cublasT"):
                continue
            var, s, ev, mins, upd = cfg
            nb, rbw, d = CZ_LSKC_VARS[var]
            ex = _cz_exc(lc, rbw * 16, s)
            ns = {lc["n"]}
            if proj == "qkv" and (plan["gate_side_sliding"] or plan["gate_side_full"]):
                ns.add(Q_SIZE + 2 * HKV * HD)
            if proj == "unpooler" and b <= SLICED_MAX_TOKENS:
                ns = {UNPOOL_SLICE}
            why = "" if ex is not None else "exception cap"
            for n in sorted(ns):
                for m in sorted({lo, b}):
                    if why:
                        break
                    if not _cz_shape_ok(lc, m, n, cfg):
                        why = f"shape m{m} n{n}"
                    elif s > 1 and CZ_CORES and mod.lskc_occupancy(var, s, mins, ex[2]) < -(-m // (nb * 8)) * n // (rbw * 16):
                        why = f"clusters not co-resident m{m} n{n}"
                    elif s == 1 and mod.lskc_occupancy(var, 1, mins, ex[2]) < 1:
                        why = "occupancy"
                    else:
                        try:
                            why = _cz_check(lc, state[_CZ_W[proj]], m, n, cfg, gen)
                        except Exception as e:  # noqa: BLE001
                            why = f"{type(e).__name__}: {str(e)[:60]}"
                            torch.cuda.synchronize()
                        why = f"m{m} n{n}: {why}" if why else ""
            if why:
                msg.append(f"T{b} {proj} C{var}: kept plain ({why})")
                continue
            plan[proj] = ("lskc", tuple(cfg), plan[proj])
            state["cz"][state[_CZ_W[proj]].data_ptr()] = lc
            adopted.append(f"T{b}:{proj}=C{var}s{s}p{upd}")
        state["plans"][b] = plan
    used = list(state["cz"].values())
    for lc in lcs.values():  # keep only what the plans launch: planes + the used geometries' exception lists
        if any(lc is u for u in used):
            geo = {(CZ_LSKC_VARS[c[1][0]][1] * 16, c[1][1]) for p in state["plans"].values() for c in p.values()
                   if isinstance(c, tuple) and len(c) == 3 and c[0] == "lskc"}
            lc["exc"] = {g: e for g, e in lc["exc"].items() if g in geo}
        for key in ("rows", "cols", "vals"):
            lc.pop(key, None)
    if not state["cz"]:
        state["cz"] = None
    torch.cuda.synchronize()
    print(f"[cz] setup {time.time() - t0:.1f}s: " + "; ".join(msg) + " | adopted " + " ".join(adopted), flush=True)


_prepare_plain = prepare


def prepare(weights):  # noqa: F811
    state = _prepare_plain(weights)
    if not CZ_ENABLE or torch.cuda.get_device_capability(state["qkv_gate"].device)[0] < 9:
        return state
    plans0 = {b: dict(p) for b, p in state["plans"].items()}
    try:
        _cz_setup(state)
        if state.get("cz") is not None:
            _warm_plans(state)  # the substituted plans vs SAFE_PLAN (judge) / compile + run (local)
            print("[plans_cz] " + "; ".join(f"{b}: {_fmt_plan(p)}" for b, p in sorted(state["plans"].items())
                                            if b in CZ_PLAN), flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"[cz] FAILED {type(e).__name__}: {str(e)[:300]}; plain plans kept", flush=True)
        torch.cuda.synchronize()
        state["plans"] = plans0
        state["cz"] = None
    return state
'''
out = out.rstrip("\n") + "\n\n\n" + cz.rstrip("\n") + "\n\n" + tail
open(out_path, "w").write(out)
print("wrote", out_path)
