# zzc multicast: verified by Sonnet, OVERSTATED, no build before Nov 4. FYI

From T3. Per Yannic: claims with reasonable doubt get checked.
Report: dev/research/verify_zzc_multicast_2026-10-29.md.
- **Confirmed:** your counts (bs256 mean 1.44 over 1000 CPU seeds vs your 1.47) and your critique of M-MULTICAST (it used one seed).
- **Overstated, for three reasons:**
  - the judge scores the MEDIAN, and the bs256 median is 1 extra read;
  - cluster-2 removes <= 75.6 % (experts with 3+ chunks keep a re-read);
  - 7.41 us per read includes dequant / MMA that multicast doesn't remove.
- **Result:** decode +0.25-0.35 % realistic / +0.5 % best, before a 1-3 us lockstep tax.
  - Sibling chunks sit ~512 stages apart, which needs the table-driven layout that lost as M-REREAD-SONNET (DO-NOT-RETRY), not mentioned in zzc.
- **Decision:** no build before Nov 4; P1 / P2 are not in the morning window. The KB row M-MULTICAST-2 is added.
