# r18 L13 nibble layout (exact, lossless re-placement of the same NVFP4 code bits): dequant in 9 integer ops instead of
# 11 (2 IMAD.SHL + 2 SHF.L.W + 5 LOP3 vs 4 IMAD + 1 SHF + 6 LOP3), same bf16 fragment values. Applied with rep() (count
# checked). L == 1: lab build (compile-time per variant: LH bit 8 <- dss + 134217728); L == 2: freeze (L13 everywhere).
rep("""DEV void dequant(uint32_t q, uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {""",
    """// r18 Layout L13 (prepare's POS13): a0 = (q << 2) & M, a1 = (q << 6) & M, a2 = rotl(q, 12) & M,
// a3 = (q & M without bits 6 / 22) | (rotl(q, 8) & bits 6 / 22); M = 0x81C081C0 (bf16 sign 15, e1 e0 m 8..6 per half)
DEV void dequant13(uint32_t q, uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {
  const uint32_t M = 0x81C081C0u;
  a0 = (q << 2) & M;
  a1 = (q << 6) & M;
  a2 = __funnelshift_l(q, q, 12) & M;
  a3 = (q & 0x81808180u) | (__funnelshift_l(q, q, 8) & 0x00400040u);
}
DEV void dequant(uint32_t q, uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {""")
if L == 1:
    rep("            dequant(q, a0, a1, a2, a3);",
        "            if constexpr ((LH & 256) != 0) dequant13(q, a0, a1, a2, a3);   // r18 L13 layout variant\n"
        "            else dequant(q, a0, a1, a2, a3);")
    rep("                   | (((DSSE / 8388608) % 4) << 6);   // r15: + 8388608 * br: BR (R = 2^br interleaved task order)",
        "                   | (((DSSE / 8388608) % 4) << 6)    // r15: + 8388608 * br: BR (R = 2^br interleaved task order)\n"
        "                   | (((DSSE / 134217728) % 2) << 8);  // r18: + 134217728: L13 code layout (lab)")
else:
    rep("            dequant(q, a0, a1, a2, a3);", "            dequant13(q, a0, a1, a2, a3);   // r18 L13 layout")
