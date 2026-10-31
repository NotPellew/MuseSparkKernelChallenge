#!/usr/bin/env python3
"""stack10q / stack10qp: the LEGAL replacement for stack10p / stack10po (KernelLab, 2026-10-31).

stack10p / stack10po prewarmed SGLang's Marlin-fallback JIT modules in a child process (subprocess.Popen). TASK.md:105
rejects a submission that "starts processes", so those two files are ILLEGAL (see ILLEGAL_DO_NOT_CHECK.md).

Here the same module list is compiled IN THE MAIN PROCESS, synchronously, as the very first step of prepare():
  Q1 _np_prewarm_inproc(dev): gptq_marlin_repack, moe_wna16_marlin (bf16, is_ep, no bias), the activation module
     (silu_and_mul with expert_ids -> sgl_kernel_jit_activation_bf16_t_true) and moe_align_block_size, each leaf op
     called on tiny constant tensors (own torch.Generator, never the global RNG; nothing derived from weights or inputs).
     The 90 s Marlin compile overlaps the small ones on a thread of THIS process, joined before the function returns.
     Our code has no subprocess / multiprocessing / os.fork / os.system / Popen. (The JIT libraries themselves run
     ninja / nvcc as compiler processes, exactly as the judge's baseline does on its own first call.)
  Q2 the prepare deadlines (_np_t0) are measured from the start of prepare(), so the prewarm counts against 300 s.
  Q3 a failed prewarm raises NpPrewarmError inside the prewarm; prepare() catches it, prints "[prewarm] FAILED ..." and
     records PATH-DEGRADED; the moe-vs-Marlin check is then SKIPPED (it would cold-JIT). NP_PREWARM_STRICT = True
     makes prepare() re-raise instead.
  Q4 stack10p's P2 / P4 are kept (moe check last, loud deadline lines, "[np1b] PATH-DEGRADED" / "path complete").
     P3's child wait / kill is gone: the moe check is admitted until NP_MOE_END_S and stops between T values after it.
O = stack10o's O1 epilogue gate (unchanged, from make_stack10p.PATCHES_O).
usage: python3 problems/decode_layer/stack/stack10p/make_stack10q.py -> cand_stack10qp.py (Q only), cand_stack10q.py (Q + O)
"""
import hashlib
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import make_stack10p as P  # noqa: E402  (BASE, BASE_MD5, PATCHES_P, PATCHES_O)

Q_DEFS = r'''

# stack10q Q1 (LEGAL in-process prewarm; replaces stack10p's child process, which TASK.md:105 forbids).
NP_PREWARM_STRICT = False   # True: a failed prewarm fails prepare(); False: loud PATH-DEGRADED, moe check skipped


class NpPrewarmError(RuntimeError):
    pass


def _np_prewarm_inproc(dev):
    """Compile, in THIS process and synchronously, every SGLang JIT module the Marlin fallback (_marlin_bank +
    _marlin_experts) loads. Only code is produced: the leaf ops run on tiny constant tensors from a private generator;
    nothing derived from weights, inputs or outputs is kept. SGLang's cache_once keeps each loaded module for the
    process, so no later call compiles. Returns {"ok", "s", "msg"}; raises NpPrewarmError on any failure."""
    import importlib.util
    import threading
    import time as _t
    t = _t.time()
    if importlib.util.find_spec("sglang") is None:
        raise NpPrewarmError("sglang is not importable")
    try:
        from sglang.kernels.ops.quantization.gptq_marlin_repack import _jit_gptq_marlin_repack_module as _r
        from sglang.kernels.ops.moe.moe_wna16_marlin import _jit_moe_wna16_marlin_module as _m
        from sglang.kernels.ops.activation.activation import silu_and_mul
        from sglang.srt.layers.moe.fused_moe_triton import moe_align_block_size
    except Exception as ex:  # noqa: BLE001
        raise NpPrewarmError(f"import: {repr(ex)[:200]}") from ex
    errs = []

    def _big():
        try:
            _m(torch.bfloat16, True, False)   # moe_wna16_marlin bf16 / is_ep / no bias: the ~90 s compile
        except BaseException as ex:  # noqa: BLE001
            errs.append(("moe_wna16_marlin", ex))

    th = threading.Thread(target=_big, name="np_prewarm_marlin", daemon=False)
    th.start()
    try:
        _r()                                  # gptq_marlin_repack
        g = torch.Generator(device=dev).manual_seed(4713)   # private: the global RNG state is never touched
        for T in (1, 2, 8, 16, 32, 64, 128, 384, 512):
            ids = torch.randint(-1, LOCAL_EXPERTS, (T, TOP_K), generator=g, dtype=torch.int32, device=dev)
            for bsm in (8, 16, 32, 48, 64):
                moe_align_block_size(ids, bsm, N_EXPERTS)
        c1 = torch.zeros(4 * TOP_K, 2 * D_EXPERT, dtype=torch.bfloat16, device=dev)
        c2 = torch.empty(4 * TOP_K, D_EXPERT, dtype=torch.bfloat16, device=dev)
        silu_and_mul(c1, c2, expert_ids=torch.zeros(4 * TOP_K, dtype=torch.int32, device=dev), expert_step=1)
        torch.cuda.synchronize()
    except BaseException as ex:  # noqa: BLE001
        errs.append(("repack/align/activation", ex))
    th.join()   # synchronous: nothing of the prewarm outlives this call
    s = _t.time() - t
    if errs:
        raise NpPrewarmError(f"after {s:.1f}s: " + "; ".join(f"{k}: {repr(e)[:160]}" for k, e in errs))
    return {"ok": True, "s": s, "msg": "ok"}


def _np_prewarm_safe(dev):
    import time as _t
    t = _t.time()
    try:
        pw = _np_prewarm_inproc(dev)
        print(f"[prewarm] in-process Marlin JIT prewarm ok in {pw['s']:.1f}s (prepare budget 300 s, TASK.md:27)",
              flush=True)
        return pw
    except NpPrewarmError as ex:
        print(f"[prewarm] FAILED after {_t.time() - t:.1f}s: {ex}", flush=True)
        if NP_PREWARM_STRICT:
            raise
        return {"ok": False, "s": _t.time() - t, "msg": str(ex)[:200]}


def _np_moe_last(st, pw, t0, deg, ph):
    """stack10q Q4: the moe-vs-Marlin check, last in prepare, admitted until NP_MOE_END_S (no child, no wait)."""
    import time as _t
    if not pw["ok"]:
        deg.append(f"Marlin JIT prewarm failed ({pw['msg'][:120]})")
    if not (st["ma_ok"] and st["bank"] is not None):
        return
    now = _t.time() - t0
    if not pw["ok"]:
        deg.append(f"moe vs Marlin check SKIPPED at {now:.0f}s (no prewarm: it would cold-JIT)")
        print(f"[deadline] {deg[-1]}: unvalidated agent MoE builds stay on", flush=True)
        return
    if now > NP_MOE_END_S:
        deg.append(f"moe vs Marlin check skipped at {now:.0f}s (NP_MOE_END_S {NP_MOE_END_S:.0f}s)")
        print(f"[deadline] {deg[-1]}: unvalidated agent MoE builds stay on", flush=True)
        return
    _np_moe_check(st, t0 + NP_MOE_END_S)
    ph("moe vs Marlin check (last)")
    if st.get("np_moe_partial") is not None:
        deg.append(f"moe vs Marlin check stopped at T={st['np_moe_partial']} (NP_MOE_END_S {NP_MOE_END_S:.0f}s)")
    if st.get("np_moe_bad"):
        o1t_ = [t for t in range(1, 9) if _np_o1_static(st, t)]
        print(f"[path] after the moe check (disabled {sorted(st['np_moe_bad'])}): T <= 8 O1 "
              f"{'ON at T ' + str(o1t_) if o1t_ else 'OFF'}; RR off for the disabled builds' T", flush=True)
        if not NP_TUNE:
            _np_warm(st)   # the Marlin path of the disabled builds, warm before any timed call
        _check_guards()
        ph("re-warm after the moe check")


def _np_moe_check('''

Q0 = ("NP_CHECK_END_S = 235.0   # (a cold Marlin JIT made the dev box's moe check ~60 s)\n",
      "NP_CHECK_END_S = 235.0   # (a cold Marlin JIT made the dev box's moe check ~60 s)\n"
      "NP_MOE_END_S = 255.0    # stack10q: the moe check (last in prepare) stops between T values after this (300 s, TASK.md:27)\n")
Q_START = ('def prepare(weights):\n    dev = weights["qkv_gate"].device\n',
           'def prepare(weights):\n'
           '    import time as _np_time_q\n'
           '    _np_prep_t0 = _np_time_q.time()   # stack10q Q2: deadlines count from here, the prewarm included\n'
           '    dev = weights["qkv_gate"].device\n'
           '    _np_pw = _np_prewarm_safe(dev)    # stack10q Q1: in-process, synchronous, first\n')
Q_T0 = ("    _np_t0 = _np_time.time()   # NotPellew h1b B3: prepare deadlines are measured from here\n",
        "    _np_t0 = _np_prep_t0   # stack10q Q2 (stack10: after the weight repack); the prewarm counts\n")
Q_DEG = ("    ths = [threading.Thread(target=_build, args=(f,)) for f in (_att7, _moe, _moe_tiny, _moe_tiny2, _moe_mid)]",
         "    _np_deg = []                   # stack10p P4\n"
         "    ths = [threading.Thread(target=_build, args=(f,)) for f in (_att7, _moe, _moe_tiny, _moe_tiny2, _moe_mid)]")

PP = P.PATCHES_P
assert len(PP) == 9 and "_np_prewarm_start()" in PP[3][1] and "_np_moe_last(st, _np_pw" in PP[8][1]
PATCHES_Q = [Q0, ("\n\ndef _np_moe_check(", Q_DEFS), PP[2], Q_START, Q_T0, Q_DEG] + PP[4:]

VARIANTS = {"cand_stack10qp.py": ("Q (legal in-process prewarm)", PATCHES_Q),
            "cand_stack10q.py": ("Q + O (legal in-process prewarm + O1 epilogue gate)", PATCHES_Q + P.PATCHES_O)}

FORBIDDEN = ("subprocess", "multiprocessing", "os.fork", "os.system", "Popen", "spawn", "os.exec", "os.posix_spawn",
             "_np_prewarm_start", "killpg")


def main():
    base = P.BASE.read_text()
    assert hashlib.md5(base.encode()).hexdigest() == P.BASE_MD5, "stack10/cand_stack10.py is not the expected base"
    for out, (what, patches) in VARIANTS.items():
        head, rest = base.split("\n", 1)
        assert head.startswith("# okc: problem=muse_decode_layer")
        s = head + f"\n# {out[5:-3]} = stack10 + {what} (stack/stack10p/make_stack10q.py)\n" + rest
        for old, new in patches:
            n = s.count(old)
            assert n == 1, (out, n, old[:90])
            s = s.replace(old, new)
        bad = [w for w in FORBIDDEN if w in s and w not in base]
        assert not bad, (out, "introduces", bad)
        (HERE / out).write_text(s)
        print(f"wrote {out} ({len(patches)} patches) md5 {hashlib.md5(s.encode()).hexdigest()}")


if __name__ == "__main__":
    main()
