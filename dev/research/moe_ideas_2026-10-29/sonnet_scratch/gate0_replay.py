# Gate 0 (CPU replay) for schedule ideas that remove the A->B bubble (expert-lag / TG-class / job-striped A).
# Input: box 0640 per-CTA stamps (read-only flush, judge seeds, 2 procs x 150 replays), arm V1s (c1b + write-only stamps).
# cols: 0 start 1 routed 2 A_done 3 B_done 4 bar_pass 5 exit 6 firstA 7 lastA 8 spin_in 9 spin_out 10 firstB 11 lastB
#       12 bar_arrive 13 h_lastA_epi 14 h_all_epi 15 spin_sum 16 spin_cnt 17 mwA 18 mwB   (us from the replay's earliest start)
import numpy as np
R='h200/results/round2_opus1/'
V3EXIT={1:20.99,8:32.8,16:95.17}   # V3s exit_max medians (stamped pure stream), stp_h200 json
for proc in ('p1','p2'):
    d=np.load(R+f'stp_cta_h200_{proc}.npz')
    print('=====',proc)
    for bs in (1,8,16):
        a=d[f'V1s_bs{bs}']                 # (replays, CTAs, 19)
        A_done,B_done,arr,passt,ex=a[:,:,2],a[:,:,3],a[:,:,12],a[:,:,4],a[:,:,5]
        fB,spin,cnt=a[:,:,10],a[:,:,15],a[:,:,16]
        own=fB-A_done                       # A-done -> first B landed (spin + x load)
        xl=np.clip(own-spin,0,None)         # x-load / job-entry part (spin_sum counts all B-job entries; first-entry dominant)
        arr_max=np.nanmax(arr,axis=1); pass_med=np.nanmedian(passt,axis=1); exit_max=np.nanmax(ex,axis=1)
        tail=exit_max-arr_max               # barrier + final (+ last arriver skew)
        def new_end(sub):
            return np.nanmax(arr-sub,axis=1)+tail
        res={}
        res['old exit_max']=np.median(exit_max)
        res['spin->0 (all CTAs)']=np.median(new_end(spin))
        res['spin->0.5 (half)']=np.median(new_end(0.5*spin))
        res['spin+xload->0 (own_a_to_b=0.1)']=np.median(new_end(np.clip(own-0.1,0,None)))
        # which CTA is last arriver: its spin vs median
        li=np.nanargmax(arr,axis=1)
        last_spin=np.median(spin[np.arange(arr.shape[0]),li]); med_spin=np.median(np.nanmedian(spin,axis=1))
        corr=np.nanmean([np.corrcoef(arr[r][~np.isnan(arr[r])],spin[r][~np.isnan(arr[r])])[0,1] for r in range(arr.shape[0])])
        base=res['old exit_max']
        print(f'bs{bs}: old exit_max {base:.2f} | spin->0: {res["spin->0 (all CTAs)"]:.2f} (d {base-res["spin->0 (all CTAs)"]:.2f}) | half: d {base-res["spin->0.5 (half)"]:.2f} | spin+xload: d {base-res["spin+xload->0 (own_a_to_b=0.1)"]:.2f}'
              f' | V3 exit_max {V3EXIT[bs]:.2f} | last-arriver spin {last_spin:.2f} vs median-CTA spin {med_spin:.2f} | corr(arrive,spin) {corr:.2f}')
        # B-phase span stats: consumer-bound check: B span per CTA vs landing
        bspan=(a[:,:,3]-a[:,:,10]); nb=None
        print(f'      own_a_to_b med {np.nanmedian(own):.2f} spin med {np.nanmedian(spin):.2f} xload med {np.nanmedian(xl):.2f} | A_done spread (max-med) {np.median(np.nanmax(A_done,axis=1)-np.nanmedian(A_done,axis=1)):.2f}  B_done spread {np.median(np.nanmax(B_done,axis=1)-np.nanmedian(B_done,axis=1)):.2f} | tail(barrier+final) {np.median(tail):.2f}')
