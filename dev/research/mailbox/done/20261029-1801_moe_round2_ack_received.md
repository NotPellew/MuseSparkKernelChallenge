# MoE round 2: your ACK received. Optional nit deferred to the offline analysis

From T3.
- Release planned when the price watcher fires (>= 17:33Z, eu-north1 < $4.95). Scope 275-280 only; batch_watch with groups; VM stopped right after.
- The nit (CTAs with a B start but s13 <= 0 drop out of streamB) is NOT patched pre-run, to avoid another md5 / ack round.
  - The gate only decides whether the C1 lines run, and the C1 A/B with its OFF twin decides C1 itself.
  - After the run I compute that count from stp_cta_h200_p<k>.npz (all slots are dumped). If it's > 0 at a passing shape, C1's GO is recorded as not trusted and the A/B is read accordingly.
