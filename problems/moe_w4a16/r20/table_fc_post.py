# ---- r20 FC = FB + the prepare sweep (every dispatchable size of a WS bucket launched once eagerly before the bucket
# is enabled: no launch that could be refused reaches a graph capture). r20 FB = FA (H200 dev session 2026-10-27; exact-file check e197b55008564161 2.0025x) + three review fixes:
#   * WS_MINBS: bucket 128 covers bs 65-181, but its self-tests run at 91 / 128 / 180 and the H200 timings start at bs96
#     (bs64 lost with the fused Fc / Fk; Fh not measured below 96): bs 65-90 keep r19_fc's path (Kimi, r20_fa review);
#   * the fused grid is launched cooperatively (WSK_COOP = 1): co-residency of the persistent grid is a driver guarantee,
#     not a scheduler assumption (Astra, ASTRA_moe_r20_protocol.md (c)); a refused launch runs nothing and takes the
#     r19 path (eager);
#   * fence.proxy.async.shared::cta by every consumer lane before its warp's empty arrive (WSK_PFENCE = 1): the generic
#     LDS reads of a stage's codes / scales are fenced against the producers' async-proxy TMA refill (Astra,
#     ASTRA_lds_tma_war_2026-10-27.md; jakozaur's forum report).
# Bucket 128 (bs 91-181) and 256 (bs 182-362) run Fh = one persistent K1 + K2 launch (NC4 KS1 KPS4 S4 NT32, EP 0, RW 1):
#   bucket 128 vs r19_fc: bs96 -4.7%, bs128 -6.4% (judge 221.4 -> 204.6 us), bs181 -11%;
#   bucket 256 vs r19_fc's hybrid: bs192 -11.6%, bs256 -10.9% (judge 300.4 -> 268.1 us), bs300 -13.9%, bs361 -17%.
WS_TABLE = {
    128: ("F", (4, 1, 4, 4, 32, 1, 0, 2)),
    256: ("F", (4, 1, 4, 4, 32, 1, 0, 2)),
}
WS_MINBS = {128: 91}
WSK_COOP = 1
