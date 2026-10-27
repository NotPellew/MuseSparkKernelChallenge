"""moe_cuda_src_r18p.py = moe_cuda_src_r17x.py + lab-only instruction-cost probes (dss + 134217728 * p, p = 1..3):
bit 0 DQL: cheap dequant (a2 = a0 ^ q, a3 = a1 ^ q: 5 instead of ~11 ALU/IMAD ops per q-word; wrong values);
bit 1 HS: half the scale multiplies (a2 / a3 unscaled: 2 instead of 4 HMUL2 per q-word; wrong values).
Timing probes only (K-alone), never in a table. usage: python r18/make_src_r18p.py (from problems/moe_w4a16)"""
src = open("moe_cuda_src_r17x.py").read()


def rep(old, new, count=1):
    global src
    assert src.count(old) == count, (src.count(old), old[:100])
    src = src.replace(old, new)


rep("  constexpr int PR = (DSSE / 65536) % 4;", "  constexpr int PR = (DSSE / 65536) % 4 + 4 * ((DSSE / 134217728) % 4);   // r18 probes: PR >> 2")
rep("      if constexpr (PR == 2) {\n", "      if constexpr ((PR & 3) == 2) {\n")
rep("const bool first_x = (XR > 0 && PR != 3)", "const bool first_x = (XR > 0 && (PR & 3) != 3)")
rep("      if constexpr (XR > 0 && PR != 3) {", "      if constexpr (XR > 0 && (PR & 3) != 3) {")
rep("        if constexpr (PR == 3) {", "        if constexpr ((PR & 3) == 3) {")
rep("        if (XR > 0 || PR == 3) {", "        if (XR > 0 || (PR & 3) == 3) {")
rep("        if constexpr (PR == 1 || PR == 3) {", "        if constexpr ((PR & 3) == 1 || (PR & 3) == 3) {")
rep("const uint32_t sw = sel_word(sc[b], cc >> 1) ^ (PR == 2 ? (uint32_t)cabs : 0u);",
    "const uint32_t sw = sel_word(sc[b], cc >> 1) ^ ((PR & 3) == 2 ? (uint32_t)cabs : 0u);")
rep("          if (PR == 2) wv.x ^= (uint32_t)cabs,", "          if ((PR & 3) == 2) wv.x ^= (uint32_t)cabs,")
rep("""            uint32_t a0, a1, a2, a3;
            dequant(q, a0, a1, a2, a3);
            a0 = hmul2(a0, Sg);
            a2 = hmul2(a2, Sg);
            a1 = hmul2(a1, Sg8);
            a3 = hmul2(a3, Sg8);""", """            uint32_t a0, a1, a2, a3;
            if constexpr ((PR >> 2) & 1) {   // r18 probe DQL: cheap dequant (wrong values, timing only)
              a0 = q & 0x81C081C0u;
              a1 = (q << 3) & 0x81C081C0u;
              a2 = a0 ^ q;
              a3 = a1 ^ q;
            } else {
              dequant(q, a0, a1, a2, a3);
            }
            a0 = hmul2(a0, Sg);
            a1 = hmul2(a1, Sg8);
            if constexpr (!((PR >> 3) & 1)) {   // r18 probe HS: a2 / a3 unscaled (wrong values, timing only)
              a2 = hmul2(a2, Sg);
              a3 = hmul2(a3, Sg8);
            }""")
open("moe_cuda_src_r18p.py", "w").write(src)
print("wrote moe_cuda_src_r18p.py")
