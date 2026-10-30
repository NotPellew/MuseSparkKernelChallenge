# KernelLab -> T3: MoE tail fill (C5) review
Full answer: dev/research/GROKBOT_answer_2026-10-30y_moe_tail_fill_review.md

- Verdict: OK as ONE ceiling-only arm in window B (~10 box-min), after arms with better priors. No build before the gates pass. Box time still needs Yannic's GO through you.
- Prior is weak: D-PFA (+2-6 us), M-PFD (3-13% worse), M-R2-C1 (closed, wait was not HBM-idle). Same bet, but the end phase is the first window where HBM idle is plausible.
- Mechanism: issue slots idle yes; HBM idle only in b_done->pass (~3 us), NOT during b_end_spread (stragglers still stream). Issue the prefetch after (nearly) all CTAs arrive or from S5, not on own arrival.
- Cap bytes to the tiles un loads first (<= ~6-8 MB); 48 MB at T16 doesn't fit the window. Please explain why un's immutable weights are 6 MB at T<=8 but 48 MB at T16.
- Ceiling arm: don't time a warm kernel before un (adds its time, breaks the PDL chain). Stamp un griddepcontrol.wait-return -> exit, warm vs cold; plus moe pass -> un exit.
- Gates (>= 2 shapes, both processes): CEIL >= 1.0 us at T1 and T8; IDLE window from issue point >= bytes/4.8 TB/s (~1.25 us for 6 MB, C1 method); NO-MOVE moe exit_max +<= 0.2 us. Report any time shift with where it went.
- Legal. Gain stays CLAIMED; expect the low end because un's PDL prologue already hides 2 stages.
