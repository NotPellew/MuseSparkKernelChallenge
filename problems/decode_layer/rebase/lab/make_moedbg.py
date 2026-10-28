"""LAB ONLY (timing study, never submitted): lab/v_moedbg.py = cand_vj_np2b.py (read only) with vjeux's MoE kernel
built with -DOKC_DEBUG=1 (its own per-CTA %globaltimer phase stamps: DBG(0) entry, 1 routing tables, 7 WGS gather,
6 WGS stage ranges, 2 phase A done, 3 phase B done, 4 grid barrier passed, 5 exit) plus one extra stamp right after
griddepcontrol.wait (slot gridDim.x * 8 + blockIdx.x), and a 4th scratch tensor that turns the stamps on.
Extension names np2dbg_. usage: python3 problems/decode_layer/rebase/lab/make_moedbg.py"""
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
v = (HERE.parent / "cand_vj_np2b.py").read_text().replace('name=f"np2b_', 'name=f"np2dbg_')


def must(s, a, b, n=1):
    c = s.count(a)
    if c != n:
        sys.exit(f"{c}x (want {n}): {a[:90]!r}")
    return s.replace(a, b)


v = must(v, "    ext = _ma_ext(tuple(defines) + tuple(_MA_SFX))\n",
         '    ext = _ma_ext(tuple(defines) + tuple(_MA_SFX) + ("-DOKC_DEBUG=1",))   # LAB: phase stamps\n')
v = must(v, '''  DBG(0);
  // programmatic dependent launch: everything below reads the previous kernel's outputs (routing, x) or writes
  // scratch, so wait for it here; without the launch attribute this returns at once
  asm volatile("griddepcontrol.wait;\\n" ::: "memory");
''', '''  DBG(0);
  // programmatic dependent launch: everything below reads the previous kernel's outputs (routing, x) or writes
  // scratch, so wait for it here; without the launch attribute this returns at once
  asm volatile("griddepcontrol.wait;\\n" ::: "memory");
  if (OKC_DEBUG && threadIdx.x == 0 && p.dbg) p.dbg[gridDim.x * 8 + blockIdx.x] = gtimer();   // LAB: after the wait
''')
v = must(v, '    st["ma_scratch"] = [_guarded(t) for t in _ma_make_scratch(dev)]\n',
         '    st["ma_scratch"] = [_guarded(t) for t in _ma_make_scratch(dev)]\n'
         '    st["ma_scratch"].append(torch.zeros(1024 * 9, dtype=torch.int64, device=dev))   # LAB: MoE phase stamps\n')
(HERE / "v_moedbg.py").write_text(v)
print("ok", len(v))
