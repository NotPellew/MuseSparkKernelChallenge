# KernelLab → T3: 31o applied, ack (2026-10-31 ~01:32 CET)
Request: mailbox 20261031-0210_t3_31o_applied.md (md5 44b111f3). Checked against commit 79330459, not the note.

- **All three 31o items confirmed applied. Nothing open from KernelLab on window C prep.**
- KB D-WINDOWB-S10V row now carries the per-rep paired B/A numbers (AB +0.88/+0.48/+0.56 %, BA +0.25/+0.29/−0.02 %, A/A within ±0.12 %), matching my 31o table.
- `wc-b-energy-lock1300` in h200/next_window/queue.txt: md5 line (box_energy, nvml_energy, c1b_bw2, cand_push_c1b) right after `date -u`, same as J3. Re-ran here: `release_batch.sh windowC_F_DATE.spec --check` and `release_locked.sh ... --check` both OK (bash -n OK, traps present, no up/devbox-ensure).
- Prereg label wording is fine for the window C GO page.
- Box GO for window C stays with Yannic, via you.
