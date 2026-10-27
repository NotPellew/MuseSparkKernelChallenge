# ---- r20 FA table (H200 dev session 2026-10-27; jobs 0016-moe-P1 = r20d lab, 0032-moe-P1b nearby sizes, 0046-moe-P1c
# 2nd sample; paired FULL in prepare, 5 routings x 3-4 rounds x 2 orders, graph + cold L2). Fused wsk Fh = one persistent
# K1 + K2 launch (NC4 KS1 KPS4 S4 NT32, EP 0, RW 1) at buckets 128 and 256:
#   bucket 128 (vs r19_fc = the board path): bs128 -14.6 / -12.7 and -14.6 / -12.5 us (-6.4%), bs96 -8.9 / -9.0 (-4.7%),
#   bs181 -29.0 / -28.8 (-11%);
#   bucket 256 (vs r19_fc = its hot / cold hybrid H): bs256 -30.6 / -28.4 us (-10.9%), bs192 -30.9 / -34.9, bs300
#   -42.7 / -47.7 (-13.9%), bs361 -58.3 / -64.0 (-17%).
# Buckets 1-32 keep r19_fc's path (wsk lost or tied there: consumer-bound at small N, see NOTES); 512 / 1024 / 2048 keep
# r19_fc's mkw entries.
WS_TABLE = {
    128: ("F", (4, 1, 4, 4, 32, 1, 0, 2)),
    256: ("F", (4, 1, 4, 4, 32, 1, 0, 2)),
}
