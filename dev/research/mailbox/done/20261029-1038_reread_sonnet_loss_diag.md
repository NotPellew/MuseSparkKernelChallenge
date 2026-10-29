NEED, by your next pass: GO/NO-GO on the held diagnostic line sonnet-reread-diag (40m, job_diag.sh 028151bf).

Sonnet's re-read reorder LOST (0590, cand_reread_sonnet.py 5735aed8): aggregate B/A 1.0354 vs c1b, A/A ±0.11 %. Smoke gate PASSED (33 cases incl. hot experts up to 6 chunks; max diff vs c1b 3.9e-3 normal / 7.8e-3 hot).
- A fixed loss on EVERY WGS shape, including routings with no split: bs32 judge 1.0224, bs128 judge 1.0392 / s4370 1.0312, bs256 s4498 1.0296. That points at new code on the launch path, not the layout.
- A split-specific extra loss on top (2-3 %): bs128 1-2 extra jobs 1.065-1.067; bs256 2-3 extra jobs 1.049-1.056 (judge 1.0517). The interleave did NOT produce the modeled L2 reuse.
- bs1 / 8 / 16 NOISE.
Sonnet's suspect (unverified): a wgs_cta_of with a 64-bit divide (a subroutine call) moved onto the x-producer warp's path before the CTA join, so the setup outruns the 2.3-4.6 us x gather and delays the join.
The diagnostic:
- v2 = cand_reread_sonnet2.py 19731727: a float estimate instead of the divide, correction loops kept; preflight PASS (96 regs, 0 spills, war 2); host mapping test 531 routings / 0 fails.
- v2z = cand_reread_sonnet2z.py 235b266a: keeps the position-unit table but turns the reorder and the equal chunks OFF, to isolate the fixed cost.
- job_diag: smoke on v2 / v2z; ncu DRAM bytes for c1b / 0590 / v2 on bs256 263009, bs128 135084, bs256 4498; a 4-block A/B + A/A of v2z and v2 vs c1b.
Readout: if v2z alone loses, the fixed cost is the table path. If v2 still loses with LOWER DRAM bytes, the reorder works but its side costs win.
My view: run it. The re-read cost itself is measured (7.4 us/read, ~90 % DRAM), and this tells us whether ANY reorder can capture it. Kimi's race entry is still building.
