#!/usr/bin/env python3
"""stack10p / stack10o / stack10po: patched copies of stack10 (stack10/cand_stack10.py 1c7a451e, md5-checked).
Neither stack10 nor the board file (v2bw4) is edited. Written 2026-10-31 (KernelLab, d32_sliding_why_and_prepare_hardening).

P = prepare hardening (host Python only; device code and every check / threshold unchanged):
  P1 a child process compiles every SGLang JIT module of the Marlin path (gptq_marlin_repack, moe_wna16_marlin
     bf16/is_ep/no-bias, the silu_and_mul activation module, moe_align_block_size) from prepare start, in parallel with
     our nvcc builds. SGLang's load_jit takes a per-build flock and publishes by rename,
     so the in-process callers wait for / reuse the child's build, and killing the child leaves no half-built module.
  P2 the moe-vs-Marlin check (the only check that can hit the ~209 s cold Marlin JIT) moves LAST, after pr / RR / O1, the
     [path] line, the warm-up, the attention self-test, v18 and gld. So a cold JIT can no longer push RR / O1 / v18 / gld
     past their deadlines (s10_skew_k30: check 22.5 -> 231.7 s, then "O1 OFF, RR OFF", "v18 skipped at 232s").
  P3 the check waits for the child until NP_MOE_WAIT_S (240 s) and stops between T values after NP_MOE_END_S (255 s);
     a late child is killed and the skip is LOUD. A build marked bad re-runs the warm-up + guards (Marlin path warm).
  P4 every deadline skip prints "[deadline] ..." and the end of prepare prints "[np1b] PATH-DEGRADED: ..." (or
     "path complete"); st["np_degraded"] holds the list.
O = O1 epilogue gate (device, Job A falsifier): the O1 epilogue compiles only into the one sk2 instance that can take it
  (o8h: MT 1, TOKR 8, NT 4, NWR 1, WSK 4, UPW 1 -> R 32, the same predicate as its prologue loads). stack10 compiles it into
  every non-FUSE BF16-out CL==1 instance (+49..61 % SASS at T=32 o / pooler / unpooler). The host only hands the O1
  extras to that instance; any other instance leaves sk2_o1_take() < 2 and the existing check raises (loud). bfp module
  renamed (s10o_), so it rebuilds.
usage: python3 problems/decode_layer/stack/stack10p/make_stack10p.py   -> cand_stack10p.py (P), cand_stack10o.py (O),
       cand_stack10po.py (P + O)
"""
import hashlib
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
BASE = HERE.parent / "stack10" / "cand_stack10.py"
BASE_MD5 = "1c7a451ee56156b7d8ca58f37b3cdf97"

PREWARM_DEFS = r'''

# stack10p P1 / P3: every SGLang JIT module _marlin_bank + _marlin_experts load (cold: ~209 s for moe_wna16_marlin on the
# dev box, s10_skew_k30), compiled in a child process from prepare start: gptq_marlin_repack, moe_wna16_marlin (bf16, is_ep,
# no bias), the activation module (silu_and_mul with expert_ids) and moe_align_block_size's kernels, the leaf ops called
# on tiny tensors so the JIT keys are the real ones. load_jit (sglang/kernels/jit/utils/compile/loader.py) flocks each build
# and publishes by rename: an in-process caller waits for the child's build and loads it; a killed child leaves only a
# .staging dir. Verified in the judge image (5070 Ti, empty cache): after the child, the in-process Marlin path runs under
# SGLANG_CRASH_ON_JIT_COMPILE=1 (the first version, repack + Marlin only, missed the activation module).
_NP_PREWARM_SRC = f"""
import threading, torch
from sglang.kernels.ops.quantization.gptq_marlin_repack import _jit_gptq_marlin_repack_module as r
from sglang.kernels.ops.moe.moe_wna16_marlin import _jit_moe_wna16_marlin_module as m
from sglang.kernels.ops.activation.activation import silu_and_mul
from sglang.srt.layers.moe.fused_moe_triton import moe_align_block_size
err = []
def big():
    try:
        m(torch.bfloat16, True, False)
    except BaseException as ex:
        err.append(ex)
th = threading.Thread(target=big)
th.start()
r()
dev = torch.device("cuda")
for T in (1, 2, 8, 16, 32, 64, 128, 384, 512):
    ids = torch.randint(-1, {LOCAL_EXPERTS}, (T, {TOP_K}), dtype=torch.int32, device=dev)
    for bsm in (8, 16, 32, 48, 64):
        moe_align_block_size(ids, bsm, {N_EXPERTS})
c1 = torch.zeros(4 * {TOP_K}, 2 * {D_EXPERT}, dtype=torch.bfloat16, device=dev)
c2 = torch.empty(4 * {TOP_K}, {D_EXPERT}, dtype=torch.bfloat16, device=dev)
silu_and_mul(c1, c2, expert_ids=torch.zeros(4 * {TOP_K}, dtype=torch.int32, device=dev), expert_step=1)
torch.cuda.synchronize()
th.join()
if err:
    raise err[0]
print("np prewarm ok", flush=True)
"""


def _np_prewarm_start():
    import importlib.util
    import subprocess
    import sys
    import tempfile
    try:
        if importlib.util.find_spec("sglang") is None:
            return None
        log = tempfile.NamedTemporaryFile("w", prefix="np_prewarm_", suffix=".log", delete=False)
        p = subprocess.Popen([sys.executable, "-c", _NP_PREWARM_SRC], stdout=log, stderr=subprocess.STDOUT,
                             stdin=subprocess.DEVNULL, start_new_session=True)
        log.close()
        return (p, log.name)
    except Exception as ex:  # noqa: BLE001
        print(f"[deadline] Marlin JIT prewarm did not start: {repr(ex)[:160]}", flush=True)
        return None


def _np_prewarm_tail(pw):
    try:
        with open(pw[1]) as fh:
            return " | ".join(fh.read().strip().splitlines()[-3:])[-300:]
    except Exception:  # noqa: BLE001
        return ""


def _np_prewarm_kill(pw):
    import os
    import signal
    p = pw[0]
    if p.poll() is None:
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except Exception:  # noqa: BLE001
            p.kill()
        p.wait()


def _np_prewarm_wait(pw, deadline_abs):
    """(ok, message): the child finished cleanly before deadline_abs; a late child is killed."""
    import subprocess
    import time as _t
    p = pw[0]
    try:
        rc = p.wait(timeout=max(0.0, deadline_abs - _t.time()))
    except subprocess.TimeoutExpired:
        _np_prewarm_kill(pw)
        return False, "Marlin JIT prewarm still running at the wait deadline: killed"
    if rc != 0:
        return False, f"Marlin JIT prewarm failed rc={rc}: {_np_prewarm_tail(pw)}"
    return True, "ok"


def _np_moe_last(st, pw, t0, deg, ph):
    """stack10p P2 / P3: the moe-vs-Marlin check, last in prepare and bounded."""
    import time as _t
    if not (st["ma_ok"] and st["bank"] is not None):
        if pw is not None:
            _np_prewarm_kill(pw)
        return
    now = _t.time() - t0
    if pw is None:   # no child (spawn failed): stack10's in-process behaviour, admitted only before NP_CHECK_S
        if now > NP_CHECK_S:
            deg.append(f"moe vs Marlin check skipped at {now:.0f}s (no prewarm, NP_CHECK_S {NP_CHECK_S:.0f}s)")
            print(f"[deadline] {deg[-1]}: unvalidated agent MoE builds stay on", flush=True)
            return
    else:
        ok, msg = _np_prewarm_wait(pw, t0 + NP_MOE_WAIT_S)
        ph("Marlin JIT prewarm wait")
        if not ok:
            deg.append(f"moe vs Marlin check SKIPPED at {_t.time() - t0:.0f}s ({msg})")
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

PATCHES_P = [
    ("NP_CHECK_END_S = 235.0   # (a cold Marlin JIT made the dev box's moe check ~60 s)\n",
     "NP_CHECK_END_S = 235.0   # (a cold Marlin JIT made the dev box's moe check ~60 s)\n"
     "NP_MOE_WAIT_S = 240.0   # stack10p: the moe check (last in prepare) waits for the Marlin JIT prewarm until this\n"
     "NP_MOE_END_S = 255.0    # stack10p: ... and stops between T values after this (prepare limit 300 s, TASK.md:20)\n"),
    ("\n\ndef _np_moe_check(", PREWARM_DEFS),
    ('            print(f"[np1b] moe check stopped at T={T} (prepare deadline)", flush=True)\n',
     '            print(f"[deadline] moe check stopped at T={T} (prepare deadline)", flush=True)\n'
     '            st["np_moe_partial"] = T\n'),
    ("    ths = [threading.Thread(target=_build, args=(f,)) for f in (_att7, _moe, _moe_tiny, _moe_tiny2, _moe_mid)]",
     "    _np_pw = _np_prewarm_start()   # stack10p P1\n"
     "    _np_deg = []                   # stack10p P4\n"
     "    ths = [threading.Thread(target=_build, args=(f,)) for f in (_att7, _moe, _moe_tiny, _moe_tiny2, _moe_mid)]"),
    ('        print(f"[np1b] builds late {sorted(late)} failed {sorted(np_failed)} {[repr(e)[:160] for e in errs]}", flush=True)\n',
     '        print(f"[np1b] builds late {sorted(late)} failed {sorted(np_failed)} {[repr(e)[:160] for e in errs]}", flush=True)\n'
     '        _np_deg.append(f"builds off {sorted(np_off)}")\n'),
    ('        print(f"[np1b] bf16_proj skipped at {_np_time.time() - _np_t0:.0f}s", flush=True)\n',
     '        print(f"[deadline] bf16_proj skipped at {_np_time.time() - _np_t0:.0f}s", flush=True)\n'
     '        _np_deg.append("bf16_proj skipped")\n'),
    ("        if not st[\"ma_ok\"] or _np_left(NP_BANK_S) > 0:   # NotPellew h1b B3\n"
     "            st[\"bank\"] = _marlin_bank(weights)\n",
     "        if not st[\"ma_ok\"] or _np_left(NP_BANK_S) > 0:   # NotPellew h1b B3\n"
     "            st[\"bank\"] = _marlin_bank(weights)\n"
     "        else:\n"
     "            _np_deg.append(f\"Marlin bank skipped at {_np_time.time() - _np_t0:.0f}s (NP_BANK_S {NP_BANK_S:.0f}s)\")\n"
     "            print(f\"[deadline] {_np_deg[-1]}: no moe check, no Marlin fallback\", flush=True)\n"),
    ("    if st.get(\"bfp\") is not None and _np_left(NP_CHECK_S) > 0:\n"
     "        _np_pr_check(st)    # NotPellew h1b B5\n"
     "        _np_ph(\"fused pooler/router check\")\n"
     "    if st[\"ma_ok\"] and st[\"bank\"] is not None and _np_left(NP_CHECK_S) > 0:\n"
     "        _np_moe_check(st, _np_t0 + NP_CHECK_END_S)   # NotPellew h1b B4\n"
     "        _np_ph(\"moe vs Marlin check\")\n"
     "    if _np_left(NP_CHECK_S) > 0:\n"
     "        _np_rr_check(st)    # NotPellew np2rr\n"
     "        _np_ph(\"np2rr RR check\")\n"
     "    if _np_left(NP_CHECK_S) > 0:\n"
     "        _np_o1_check(st)    # NotPellew o1\n"
     "        _np_ph(\"o1 check\")\n",
     "    _np_late = lambda what: (_np_deg.append(f\"{what} skipped at {_np_time.time() - _np_t0:.0f}s (NP_CHECK_S {NP_CHECK_S:.0f}s)\"),\n"
     "                             print(f\"[deadline] {_np_deg[-1]}\", flush=True))\n"
     "    if st.get(\"bfp\") is not None:\n"
     "        if _np_left(NP_CHECK_S) > 0:\n"
     "            _np_pr_check(st)    # NotPellew h1b B5\n"
     "            _np_ph(\"fused pooler/router check\")\n"
     "        else:\n"
     "            _np_late(\"fused pooler/router check\")\n"
     "    # stack10p P2: the moe vs Marlin check runs last (_np_moe_last), so a cold Marlin JIT cannot delay RR / O1\n"
     "    if _np_left(NP_CHECK_S) > 0:\n"
     "        _np_rr_check(st)    # NotPellew np2rr\n"
     "        _np_ph(\"np2rr RR check\")\n"
     "    else:\n"
     "        _np_late(\"RR check (RR OFF)\")\n"
     "    if _np_left(NP_CHECK_S) > 0:\n"
     "        _np_o1_check(st)    # NotPellew o1\n"
     "        _np_ph(\"o1 check\")\n"
     "    else:\n"
     "        _np_late(\"O1 check (O1 OFF)\")\n"),
    ("    _np2_v18_prepare(weights, st, _np_t0)   # NotPellew np2 N3 (deadline-admitted; np1 behaviour if skipped / failed)\n"
     "    _gld_lt_prepare(st, _np_t0)             # NotPellew gld G1 (deadline-admitted; torch.mm if skipped / failed)\n"
     "    return st\n",
     "    _np2_v18_prepare(weights, st, _np_t0)   # NotPellew np2 N3 (deadline-admitted; np1 behaviour if skipped / failed)\n"
     "    if st.get(\"v18\") is None:\n"
     "        _np_deg.append(\"v18 off\")\n"
     "    if _np_time.time() - _np_t0 > GLD_LT_S:\n"
     "        _np_deg.append(f\"gld skipped at {_np_time.time() - _np_t0:.0f}s (GLD_LT_S {GLD_LT_S:.0f}s)\")\n"
     "        print(f\"[deadline] {_np_deg[-1]}\", flush=True)\n"
     "    _gld_lt_prepare(st, _np_t0)             # NotPellew gld G1 (deadline-admitted; torch.mm if skipped / failed)\n"
     "    _np_moe_last(st, _np_pw, _np_t0, _np_deg, _np_ph)   # stack10p P2 / P3\n"
     "    st[\"np_degraded\"] = tuple(_np_deg)\n"
     "    if _np_deg:\n"
     "        print(\"[np1b] PATH-DEGRADED: \" + \"; \".join(_np_deg), flush=True)\n"
     "    else:\n"
     "        print(\"[np1b] path complete: no deadline skip\", flush=True)\n"
     "    print(f\"[np1b] prepare total {_np_time.time() - _np_t0:.1f}s moe_bad {sorted(st.get('np_moe_bad', ()))}\", flush=True)\n"
     "    return st\n"),
]

O1G = "MT == 1 && TOKR == 8 && NT == 4 && NWR == 1 && WSK == 4 && UPW == 1"
PATCHES_O = [
    ("    if constexpr (!FUSE && sizeof(OutT) == 2 && CL == 1 && R4 <= 32 && (32 % R4) == 0) {\n",
     f"    if constexpr (!FUSE && sizeof(OutT) == 2 && CL == 1 && R4 <= 32 && (32 % R4) == 0 && {O1G}) {{   // stack10o: o8h only\n"),
    ("    } else if constexpr (sizeof(OutT) == 2 && CL == 1) {\n"
     "      if (g_o1_x2 != nullptr && M <= 8 && N / R == 256) {\n",
     f"    }} else if constexpr (sizeof(OutT) == 2 && CL == 1 && {O1G}) {{   // stack10o: only o8h has the O1 epilogue\n"
     "      if (g_o1_x2 != nullptr && M <= 8 && N / R == 256) {\n"),
    ('            name=f"s9b_dl_okc_bf16proj_v86y4_{arch}"',
     '            name=f"s10o_dl_okc_bf16proj_v86y4_{arch}"'),
]

# 2026-10-31: P starts a child process, which TASK.md:105 forbids -> P and P + O are ILLEGAL (ILLEGAL_DO_NOT_CHECK.md).
# Only O is generated now; PATCHES_P stays importable for make_stack10q.py (the legal in-process version).
VARIANTS = {"cand_stack10o.py": ("O", PATCHES_O)}


def main():
    base = BASE.read_text()
    assert hashlib.md5(base.encode()).hexdigest() == BASE_MD5, "stack10/cand_stack10.py is not the expected base"
    for out, (what, patches) in VARIANTS.items():
        head, rest = base.split("\n", 1)
        assert head.startswith("# okc: problem=muse_decode_layer")
        s = head + f"\n# {out[5:-3]} = stack10 + {what} (stack/stack10p/make_stack10p.py)\n" + rest
        for old, new in patches:
            n = s.count(old)
            assert n == 1, (out, n, old[:90])
            s = s.replace(old, new)
        (HERE / out).write_text(s)
        print(f"wrote {out} ({len(patches)} patches) md5 {hashlib.md5(s.encode()).hexdigest()}")


if __name__ == "__main__":
    main()
