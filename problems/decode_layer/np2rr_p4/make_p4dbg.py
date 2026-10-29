"""LAB ONLY (timing study of np2rr "Problem 4", never submitted). Generates two stamp variants from read-only bases:
  p4_w.py  = rebase/cand_vj_np2w.py   (f94e8b59)  sk2f -> _route_split -> MoE
  p4_rr.py = rebase/cand_vj_np2rr2a.py (59519542) sk2f (routes in its tail) -> MoE (rstd prologue before route())
Both get the same instrumentation, so their difference is the np2rr change:
  * bf16_proj built with -DSK2_DIAG=1 and the FUSED pooler+router launch given dg = 32 and a stamp buffer through a host
    setter (sk2_set_p4dbg): sk2's own per-CTA record, dbg[8192 + 3 cta] = {SM id, start, end} (%globaltimer).
    (Diag branches compile in for every sk2 launch in both variants; only the fused launch gets dg = 32.)
  * the MoE built with -DOKC_DEBUG=1 (vjeux's per-CTA DBG stamps: 0 entry, 1 routing tables, 2 phase A, 3 phase B,
    4 grid barrier, 5 exit) + after griddepcontrol.wait (slot 8G + cta) + right before route() (slot 9G + cta; in p4_rr
    that is after the rstd prologue) + a 4th scratch tensor that turns them on.
  * p4_w only: _route_split stamps its start (after gdc_wait) and end per program into a stamp buffer.
  * extension names p4w_ / p4rr_ (no build is shared with the bases or each other; attention is unchanged and shared).
usage: python3 problems/decode_layer/np2rr_p4/make_p4dbg.py
"""
import hashlib
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
REB = HERE.parent / "rebase"
BASES = {"w": ("cand_vj_np2w.py", "f94e8b59fd6080533f379383e6506085", "np2w_", "np2b_"),
         "rr": ("cand_vj_np2rr2a.py", "59519542", "np2rra_", "np2rra_")}


def build(tag):
    fn, md5, bfp_pre, moe_pre = BASES[tag]
    s = (REB / fn).read_text()
    h = hashlib.md5(s.encode()).hexdigest()
    if not h.startswith(md5):
        sys.exit(f"{fn}: md5 {h} != {md5}")

    def sub(old, new, count=1):
        nonlocal s
        c = s.count(old)
        if c != count:
            sys.exit(f"{tag}: {c}x (want {count}): {old[:110]!r}")
        s = s.replace(old, new)

    pre = f"p4{tag}_"
    # ---- names
    sub(f'name=f"{bfp_pre}dl_okc_bf16proj_v86y4_{{arch}}"', f'name=f"{pre}dl_okc_bf16proj_v86y4_{{arch}}"')
    sub(f'name=f"{moe_pre}dl_okc_moe_w4a16_v216x_{{tag}}_sm{{arch}}"', f'name=f"{pre}dl_okc_moe_w4a16_v216x_{{tag}}_sm{{arch}}"')
    # ---- bf16_proj: SK2_DIAG + the fused launch's dg / dbg from a host setter
    sub('extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}"] + ([f"-DSK2_DELAY_ESC={bfp__SK2_DELAY}"] if bfp__SK2_DELAY else []),',
        'extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}", "-DSK2_DIAG=1"] + ([f"-DSK2_DELAY_ESC={bfp__SK2_DELAY}"] if bfp__SK2_DELAY else []),   # LAB p4')
    sub("static int g_sk2_pdl = 0;\nvoid sk2_set_pdl(int64_t n) { g_sk2_pdl = (int)n; }\n",
        "static int g_sk2_pdl = 0;\nvoid sk2_set_pdl(int64_t n) { g_sk2_pdl = (int)n; }\n"
        "static unsigned long long* g_p4_dbg = nullptr;   // LAB p4: per-CTA {SM, start, end} of the fused launch\n"
        "void sk2_set_p4dbg(int64_t p) { g_p4_dbg = reinterpret_cast<unsigned long long*>(p); }\n")
    sub("void sk2_set_pdl(int64_t n);\n", "void sk2_set_pdl(int64_t n);\nvoid sk2_set_p4dbg(int64_t p);\n")
    sub('''f"{nacc}, 1, __nv_bfloat16, true>(Ws, x, out, ptab, pmax, base4, M, 4096, 8192, 0, nullptr, "''',
        '''f"{nacc}, 1, __nv_bfloat16, true>(Ws, x, out, ptab, pmax, base4, M, 4096, 8192, g_p4_dbg ? 32 : 0, g_p4_dbg, "''')
    sub('"sk2f", "sk2_set_pdl"', '"sk2f", "sk2_set_pdl", "sk2_set_p4dbg"')
    # ---- MoE: OKC_DEBUG + after-wait + before-route stamps + the stamp scratch
    sub("    ext = _ma_ext(tuple(defines) + tuple(_MA_SFX))\n",
        '    ext = _ma_ext(tuple(defines) + tuple(_MA_SFX) + ("-DOKC_DEBUG=1",))   # LAB p4: phase stamps\n')
    sub('''  asm volatile("griddepcontrol.wait;\\n" ::: "memory");
#if OKC_WS
  if (tid >= NT) { ws_helper''', '''  asm volatile("griddepcontrol.wait;\\n" ::: "memory");
  if (OKC_DEBUG && threadIdx.x == 0 && p.dbg) p.dbg[gridDim.x * 8 + blockIdx.x] = gtimer();   // LAB p4: after the wait
#if OKC_WS
  if (tid >= NT) { ws_helper''')
    old_route = "  route(p, S);\n#if OKC_WGS && OKC_WGSPR\n"
    sub(old_route, "  if (OKC_DEBUG && threadIdx.x == 0 && p.dbg) p.dbg[gridDim.x * 9 + blockIdx.x] = gtimer();   // LAB p4: before route()\n" + old_route)
    sub('    st["ma_scratch"] = [_guarded(t) for t in _ma_make_scratch(dev)]\n',
        '    st["ma_scratch"] = [_guarded(t) for t in _ma_make_scratch(dev)]\n'
        '    st["ma_scratch"].append(torch.zeros(1024 * 10, dtype=torch.int64, device=dev))   # LAB p4: MoE stamps\n')
    # ---- p4_w: _route_split start / end stamps
    if tag == "w":
        sub("def _route_split(POOLED, LOGITS, BIAS, GPRE, IDS, WTS, XOUT, LS, LIDS, PERMUTED: tl.constexpr, USE_PDL: tl.constexpr = False):",
            "def _route_split(POOLED, LOGITS, BIAS, GPRE, IDS, WTS, XOUT, LS, LIDS, PERMUTED: tl.constexpr, USE_PDL: tl.constexpr = False,\n"
            "                 P4DBG=None, P4: tl.constexpr = False):")
        sub('''        tl.extra.cuda.gdc_wait()   # pooled / logits are the producer's output
    logit = tl.load(LOGITS + t * 256 + e)''', '''        tl.extra.cuda.gdc_wait()   # pooled / logits are the producer's output
    if P4:   # LAB p4: start (after the wait)
        tl.store(P4DBG + t * 2, tl.inline_asm_elementwise("mov.u64 $0, %globaltimer;", "=l,r", [t], dtype=tl.int64, is_pure=False, pack=1))
    logit = tl.load(LOGITS + t * 256 + e)''')
        sub('''        tl.store(XOUT + t * 4096 + c, x.to(tl.bfloat16))


@triton.jit
def _moe_align''', '''        tl.store(XOUT + t * 4096 + c, x.to(tl.bfloat16))
    if P4:   # LAB p4: end
        tl.store(P4DBG + t * 2 + 1, tl.inline_asm_elementwise("mov.u64 $0, %globaltimer;", "=l,r", [t], dtype=tl.int64, is_pure=False, pack=1))


@triton.jit
def _moe_align''')
        sub('''data["local_start"], lids, PERMUTED=not (use_marlin or use_ma), num_warps=8, USE_PDL=_pdl(T), launch_pdl=_pdl(T))
    elif v2:''', '''data["local_start"], lids, PERMUTED=not (use_marlin or use_ma), num_warps=8, USE_PDL=_pdl(T), launch_pdl=_pdl(T),
                           P4DBG=P4_RDBG, P4=P4_RDBG is not None)   # LAB p4
    elif v2:''')
        sub("def _after_attention(data, state, o_in, gate, T):",
            "P4_RDBG = None   # LAB p4: _route_split stamp buffer (int64 [2 x 64]); set by the driver\n\n\n"
            "def _after_attention(data, state, o_in, gate, T):")
    s = s.replace("# okc: problem=muse_decode_layer\n", "# okc: problem=muse_decode_layer\n# LAB ONLY p4 stamp variant (np2rr_p4/make_p4dbg.py): never submit\n", 1)
    out = HERE / f"p4_{tag}.py"
    out.write_text(s)
    print(f"wrote {out.name} md5 {hashlib.md5(s.encode()).hexdigest()}")


for t in ("w", "rr"):
    build(t)
