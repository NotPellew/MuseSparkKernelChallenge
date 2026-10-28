"""LAB ONLY (next-window experiment, ROOFLINE_np2b.md §6 / §11): use the PDL window before sk2's griddepcontrol.wait
for more weight traffic. Variants of cand_vj_np2c.py (read only), extension names np2s<tag>_:
  v_pdln4.py / v_pdln16.py  BFP_PDL_N 2 -> 4 / 16 (smem stages issued before the wait; capped at NSTAGE and nst)
  v_skpf8.py / v_skpf32.py  + every CTA's producer thread prefetches its next 8 / 32 weight stages into L2
                            (cp.async.bulk.prefetch.L2, stage-major stream: wsrc + stage * wstride, WBY bytes each)
                            right after the P smem stages, before the wait (T <= 32: the PDL launches only)
usage: python3 problems/decode_layer/rebase/lab/make_skpf.py"""
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
base = (HERE.parent / "cand_vj_np2c.py").read_text()


def must(s, a, b, n=1):
    c = s.count(a)
    if c != n:
        sys.exit(f"{c}x (want {n}): {a[:90]!r}")
    return s.replace(a, b)


def variant(tag, pdln=None, q=None):
    v = base.replace('name=f"np2c_', f'name=f"np2s{tag}_')
    if pdln is not None:
        v = must(v, "BFP_PDL_N = 2   #", f"BFP_PDL_N = {pdln}   # LAB {tag} (was 2) #")
    if q is not None:
        v = must(v, '''      bulk_g2s(sbase + st * SST + XBY, wsrc + (size_t)(gs0 + st) * wstride, WBY, full0 + 8 * st);
    }
    if (pdl) asm volatile("griddepcontrol.wait;" ::: "memory");''', f'''      bulk_g2s(sbase + st * SST + XBY, wsrc + (size_t)(gs0 + st) * wstride, WBY, full0 + 8 * st);
    }}
    if (pdl)   // LAB {tag}: this CTA's next stages into L2 while the previous kernel finishes
      for (int st = P; st < P + {q} && st < nst; ++st)
        asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(wsrc + (size_t)(gs0 + st) * wstride), "r"((unsigned)WBY) : "memory");
    if (pdl) asm volatile("griddepcontrol.wait;" ::: "memory");''')
    (HERE / f"v_{tag}.py").write_text(v)
    print(tag, len(v))


variant("pdln4", pdln=4)
variant("pdln16", pdln=16)
variant("skpf8", q=8)
variant("skpf32", q=32)
