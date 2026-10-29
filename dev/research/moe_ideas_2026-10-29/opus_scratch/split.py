"""Gate-0 replay: the c1b MoE split into an A kernel and a B kernel (PDL edge, no co-residency: 215 KB smem / 160 regs
per CTA, MEASURED ncu launch__shared_mem_per_block 215,808 B). Per CTA c (V1s stamps, 0640):
  A kernel CTA exits at its helper's last A epilogue + credit (slot 17) + e_exit
  B kernel CTA starts on that SM at Aexit + e_launch, issues its first B units at once (weights do not depend on A);
  they land t_tma later. griddepcontrol.wait returns at max_c Aexit + PDL edge (0.512 us MEASURED, D-HANDOFF-R2);
  inter loads from L2 (x_l2) after that. B processing as measured (first B landed -> B done), later B-entry spins removed.
  End = max(B done + Bdone->arrive) + barrier + final (as measured)."""
import numpy as np
from tl import load, col, JOBS
PDL = 0.512
for (e_exit, e_launch, t_tma, x_l2) in ((0.2, 0.3, 1.5, 0.3), (0.3, 0.5, 2.0, 0.4)):
    print(f'--- e_exit {e_exit} e_launch {e_launch} t_tma {t_tma} x_l2 {x_l2}')
    for bs in ('bs1', 'bs8', 'bs16'):
        out = []
        for p in ('p1', 'p2'):
            a = load(p, 'V1s', bs)
            cr, fB, Bd, arr, pas, ex, s10, s11, ssum = (col(a, s) for s in (17, 12, 3, 16, 4, 5, 10, 11, 14))
            ok = np.all(np.isfinite(np.stack([cr, fB, Bd, arr, ex], 0)), axis=(0, 2))
            cr, fB, Bd, arr, pas, ex, s10, s11, ssum = (x[ok] for x in (cr, fB, Bd, arr, pas, ex, s10, s11, ssum))
            extra = np.clip(ssum - (s11 - s10), 0, None)
            aex = cr + e_exit
            gw = np.nanmax(aex, 1, keepdims=True) + PDL
            bstart = np.maximum(aex + e_launch + t_tma, gw + x_l2)
            bd = bstart + (Bd - fB - extra)
            bar = np.nanmax(pas, 1) - np.nanmax(arr, 1); fin = np.nanmax(ex, 1) - np.nanmax(pas, 1)
            end = np.nanmax(bd + (arr - Bd), 1) + bar + fin
            out.append(float(np.median(end - np.nanmax(ex, 1))))
        print(f'  {bs}: split A|B minus today (us, + = slower): {out[0]:+.2f} / {out[1]:+.2f}')
