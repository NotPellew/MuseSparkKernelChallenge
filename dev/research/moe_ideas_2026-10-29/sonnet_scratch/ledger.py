# Sonnet desk study: per-CTA time ledger from the round-2 stamp arrays (box 0640, read-only flush, judge seeds).
# cols of V1s/V2fs arrays (stp_run.CTA_SLOTS + CTA_DUR):
# 0 start 1 routed 2 A_done 3 B_done 4 barrier_pass 5 exit 6 firstA_landed 7 lastA_landed 8 spin_entry 9 spin_exit
# 10 firstB_landed 11 lastB_landed 12 barrier_arrive 13 helper_lastA_epi 14 helper_all_epi 15 spin_sum 16 spin_cnt 17 mwA 18 mwB
# V3s: 0 start 1.. NaN except 5 exit, 6 firstA, 7 lastA, 11 lastB (slot13)
import numpy as np, sys
R = 'h200/results/round2_opus1/'
names = ['start','routed','A_done','B_done','bar_pass','exit','firstA','lastA','spin_in','spin_out','firstB','lastB','bar_arrive','h_lastA','h_all','spin_sum','spin_cnt','mwA','mwB']
def med(x): return float(np.nanmedian(x))
for proc in ('p1','p2'):
    d = np.load(R+f'stp_cta_h200_{proc}.npz')
    print('=======',proc)
    for bs in (1,8,16):
        v1 = d[f'V1s_bs{bs}']; v3 = d[f'V3s_bs{bs}']; v2 = d[f'V2fs_bs{bs}']
        print(f'--- bs{bs}: V1s {v1.shape}')
        # per-replay: critical CTA = latest exit
        for tag,a in (('V1s',v1),('V2fs',v2),('V3s',v3)):
            ex = a[:,:,5]
            crit = np.nanargmax(np.where(np.isnan(ex),-1,ex),axis=1)
            rows = a[np.arange(a.shape[0]),crit,:]
            medcta = np.nanmedian(a,axis=1)   # per-replay median over CTAs
            print(f' {tag} critical-CTA (latest exit) medians over replays / median-CTA medians:')
            s=''
            for k in (6,7,2,10,11,3,12,4,5,17,18,15):
                s+=f' {names[k]}={med(rows[:,k]):.2f}/{med(medcta[:,k]):.2f}'
            print(s)
            # who is the critical CTA: is its exit determined by late firstA (slow start), long A, long B?
            print('   crit idx histogram (top):', np.bincount(crit, minlength=132).argsort()[-5:][::-1], np.sort(np.bincount(crit, minlength=132))[-5:][::-1])
