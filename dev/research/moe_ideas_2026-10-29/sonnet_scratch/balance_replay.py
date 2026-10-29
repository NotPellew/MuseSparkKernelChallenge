# Gate 0: static combined-count balancing (A and B ranges no longer split independently): replay on V1s stamps.
# new arrival of CTA c = arr_c + (Tb_c - T_c) * tau_c with tau_c = that CTA's own per-unit B cadence (B_done-firstB)/nB (conservative: includes tail)
import numpy as np
R='h200/results/round2_opus1/'
G=132
md=lambda a,c:(a*c)//G
J={1:3,8:5,16:15}
for proc in ('p1','p2'):
    d=np.load(R+f'stp_cta_h200_{proc}.npz')
    for bs in (1,8,16):
        j=J[bs]; nA=j*512; nB=j*256
        if bs==1:
            J0=(j+1)>>1; a0=J0*512; a1=(j-J0)*512; b0=J0*256; b1=(j-J0)*256
            A=np.array([md(a0,c+1)-md(a0,c)+md(a1,c+1)-md(a1,c) for c in range(G)])
            B=np.array([md(b0,c+1)-md(b0,c)+md(b1,c+1)-md(b1,c) for c in range(G)])
        else:
            A=np.array([md(nA,c+1)-md(nA,c) for c in range(G)]); B=np.array([md(nB,c+1)-md(nB,c) for c in range(G)])
        T=A+B; tot=T.sum()
        # balanced: give the extra units to CTAs that are NOT slow?  Use plain md split of the total, B takes the difference
        Tb=np.array([md(tot,c+1)-md(tot,c) for c in range(G)])
        a=d[f'V1s_bs{bs}']
        arr=a[:,:,12]; fB=a[:,:,10]; bd=a[:,:,3]
        tau=(bd-fB)/np.maximum(B[None,:],1)           # per-unit B cadence incl. tail (conservative: overstates)
        tauc=np.nanmedian(tau,axis=0)                  # per-CTA median cadence (systematic part)
        base=np.nanmax(arr,axis=1)
        # (a) naive: same Tb assignment
        new=arr+(Tb-T)[None,:]*tauc[None,:]
        g1=np.nanmedian(base-np.nanmax(new,axis=1))
        # (b) smart: give the extra units to the CTAs with the smallest tauc (systematically fast), keep sum
        order=np.argsort(tauc)                       # fastest first
        Ts=np.full(G,tot//G); Ts[order[:tot-(tot//G)*G]]+=1
        new2=arr+(Ts-T)[None,:]*tauc[None,:]
        g2=np.nanmedian(base-np.nanmax(new2,axis=1))
        # (c) bound: every CTA ends at the median arrival + 0 (perfect fluid balance), units fractional
        print(f'{proc} bs{bs}: base arrive_max {np.nanmedian(base):.2f} | balanced-count gain {g1:.2f} us (naive) / {g2:.2f} (extras to systematically fast CTAs) | T max {T.max()}->{Tb.max()} ; tauc median {np.nanmedian(tauc):.2f}')
