# Time ledger from per-CTA stamps (V1s = c1b + write-only stamps; V3s = pure stream, stamped), read-only flush, judge seeds, p1+p2 pooled by median.
import numpy as np
R='h200/results/round2_opus1/'
def med(x): return float(np.nanmedian(x))
rows={}
for bs in (1,8,16):
    acc={k:[] for k in ['firstA','Astream','Atail','wait','Bstream','Btail','arrgap','strag','barrier','final','exit_max','v3_first','v3_exit_med','v3_exit_max','v3_lastB_med']}
    for p in ('p1','p2'):
        d=np.load(R+f'stp_cta_h200_{p}.npz'); a=d[f'V1s_bs{bs}']; v=d[f'V3s_bs{bs}']
        for r in range(a.shape[0]):
            x=a[r]
            if np.isnan(x[:,[2,3,6,7,10,11,12,5,4]]).any(): continue
            acc['firstA'].append(med(x[:,6])); acc['Astream'].append(med(x[:,7]-x[:,6])); acc['Atail'].append(med(x[:,2]-x[:,7]))
            acc['wait'].append(med(x[:,10]-x[:,2])); acc['Bstream'].append(med(x[:,11]-x[:,10])); acc['Btail'].append(med(x[:,3]-x[:,11]))
            acc['arrgap'].append(med(x[:,12]-x[:,3])); acc['strag'].append(np.max(x[:,12])-med(x[:,12]))
            acc['barrier'].append(med(x[:,4])-np.max(x[:,12])); acc['final'].append(np.max(x[:,5])-med(x[:,4])); acc['exit_max'].append(np.max(x[:,5]))
        for r in range(v.shape[0]):
            y=v[r]
            if np.isnan(y[:,[5,6]]).any(): continue
            acc['v3_first'].append(med(y[:,6])); acc['v3_exit_med'].append(med(y[:,5])); acc['v3_exit_max'].append(np.max(y[:,5])); acc['v3_lastB_med'].append(med(y[:,11]) if not np.isnan(y[:,11]).all() else np.nan)
    rows[bs]={k:med(v) for k,v in acc.items()}
names=[('firstA','prologue: kernel start -> first A unit landed'),('Astream','A stream (first -> last A unit landed)'),('Atail','A tail (last A landed -> A_done)'),
       ('wait','A->B wait (A_done -> first B unit consumed)'),('Bstream','B stream (first -> last B unit landed)'),('Btail','B tail (last B landed -> B_done)'),
       ('arrgap','B_done -> barrier arrive'),('strag','straggler: last arriver - median arriver'),('barrier','barrier: last arrive -> pass (median CTA)'),('final','final+exit: pass -> last CTA exit')]
print('MEDIAN-CTA TIMELINE of c1b (stamped V1s), us, summing to exit_max:')
print(f'{"":58s}  bs1    bs8    bs16')
tot={bs:0 for bs in rows}
for k,n in names:
    print(f'{n:58s} '+' '.join(f'{rows[bs][k]:6.2f}' for bs in rows)); 
    for bs in rows: tot[bs]+=rows[bs][k]
print(f'{"sum":58s} '+' '.join(f'{tot[bs]:6.2f}' for bs in rows)); print(f'{"observed exit_max (V1s)":58s} '+' '.join(f'{rows[bs]["exit_max"]:6.2f}' for bs in rows))
print(f'{"V3s pure stream: first unit landed / exit median / exit_max":58s} '+' | '.join(f'{rows[bs]["v3_first"]:.2f}/{rows[bs]["v3_exit_med"]:.2f}/{rows[bs]["v3_exit_max"]:.2f}' for bs in rows))
print('exit_max V1s - V3s exit_max:',{bs:round(rows[bs]['exit_max']-rows[bs]['v3_exit_max'],2) for bs in rows})
